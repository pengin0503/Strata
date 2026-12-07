# Strata — RX 7800 XT (`gfx1101`) Fork Agent Guide (`pengin0503/Strata`)

## Start Here (2 Authoritative Files)
1. **[`docs/NEXT_ACTION.md`](docs/NEXT_ACTION.md)** — Current records, verified local `K:\` / `D:\` paths, and the active next-action queue (single source of truth for mutable session state).
2. **[`docs/RX7800XT_MEASURED_LEDGER.md`](docs/RX7800XT_MEASURED_LEDGER.md)** — Measured wins, confirmed dead ends (do-not-retry list), and build/runtime lessons.

## Fixed Target Environment (Stock-Clocked)
- **GPU:** AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, 64 MiB Infinity Cache, 16 GB VRAM, Windows WDDM safe HIP cap `14848 MiB` = `14.50 GiB`)
- **CPU / RAM:** AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512; iGPU handles display) / 32 GB DDR5-5600 (strict 0-SSD spill)
- **OS / Toolchain:** Windows 11 + TheRock ROCm 10.2 (`K:\Strata\.rocm-win`)
- **Primary Branch:** `rx7800xt-opt` (consolidated PR workflow; no GitHub Releases or git tags; no need to build CUDA/SYCL/Metal)

## Hard Guardrails (Keep Strict — Everything Else Is Flexible)
1. **`GPU_MAX_HW_QUEUES` MUST stay UNSET** for Qwen4-35B-A3B (`=1` degrades 16K prefill by `-38.1%`; never `=6`).
2. **Windows 11 WDDM safety:** Keep `STRATA_HIP_GRAPH=0` (`STRATA_MTP_HIP_GRAPH` stays decoupled) and `STRATA_HIP_SAFE_CAP_MIB=14848`. **Never force-kill `strata.exe` mid-run** (degrades WDDM SDMA until reboot).
3. **Opt-in + Accuracy Gate:** New optimization flags default **OFF** until proven faster on real hardware with `ΔKLD = 0` (exact paths) or `ΔKLD ≤ 0.004` (non-exact, hard cap `0.006`).
4. **Zero-Spill & Scope Protection:** Avoid AMDGPU flat-scratch register spills and keep `0 B` extra SSD wear. Leave `ink_*` / `inkling2` files untouched unless explicitly requested. Preserve multi-GPU `engine/src/split/`.
5. **No Re-Testing Dead Ends:** Check `docs/RX7800XT_MEASURED_LEDGER.md` before testing an optimization idea (do not retry confirmed regressions without a new architectural reason).
6. **Persist State Outside `AGENTS.md`:** Log measured wins and failures to `docs/RX7800XT_MEASURED_LEDGER.md` and update `docs/NEXT_ACTION.md` at session end. Keep this `AGENTS.md` stable unless a permanent guardrail changes (maximizes prompt-cache hit rate).

## Agent Autonomy (How to Work Best Here)
- **Choose your own implementation:** The guardrails above define *what must hold*, not *how* to code. You are free to pick kernel designs, profiling strategies, and refactoring boundaries.
- **Explore freely:** Reading any part of the repo (including other backends or `q4lite`) for ideas is encouraged.
- **Parallelize independent work:** When researching multiple files, hypotheses, or logs, feel free to fan out parallel read-only subagents; avoid assigning concurrent edits to the same file.
- **Verify with real measurements:** State measured numbers with exact flags/context; mark code-only findings clearly as unverified static analysis.

## On-Demand Rules & Skills (`.agents/`)
- **Auto-loaded C++/HIP rule:** `.agents/rules/gfx1101-kernels.md` (activates automatically via `glob` when editing `engine/` C++/HIP files)
- **`/win11-build`** (`.agents/skills/win11-build/SKILL.md`) — Win11 ROCm 10.2 `PATH`, `mt.exe`, and `ninja` build steps
- **`/win11-bench`** (`.agents/skills/win11-bench/SKILL.md`) — Standard RX 7800 XT A/B benchmark & KLD verification
- **`/log-result`** (`.agents/skills/log-result/SKILL.md`) — Persist measured wins/failures and push via OpenSSL git backend
