# Fork Scope — RX 7800 XT (`gfx1101`) Windows 11 Personal Fork

> Updated: 2026-12-07 (supersedes the 2026-12-02 Inkling-only scope note).

## Primary Optimization Target
- **Hardware / OS:** AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM / `14848 MiB` WDDM cap) + Ryzen 7 9700X + 32 GB DDR5 on **Windows 11** with TheRock ROCm 10.2.
- **Active Engines & Models:** `strata.exe` (`engine/`), `strata-q4-lite.exe` (`engine/src/q4lite/`), Qwen4-35B-A3B (`IQ3_XXS`, `UD-IQ3_S`), Gemma 4, and MiniCPM 5.

## Lightweight Boundaries
- **In scope for changes:** `engine/` (HIP/RDNA 3 `gfx1101` & Zen 5 CPU paths), `tools/` (Windows 11 PowerShell scripts), `docs/`, and `.agents/`.
- **Keep intact:** `engine/src/split/` (multi-GPU support) and historical ledgers (`docs/RX7800XT_MEASURED_LEDGER.md`, `docs/bench-results/`, `docs/history/`, `docs/research/`, `PROGRESS.md`).
- **Leave untouched unless explicitly asked:** `ink_*` / `inkling2` files.
- **Explore freely:** Reading any code in the tree for ideas is encouraged, and negative benchmark results count as valuable discoveries — log them in `docs/RX7800XT_MEASURED_LEDGER.md`.
