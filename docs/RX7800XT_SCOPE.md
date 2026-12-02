# Fork scope — what this fork works on (and what it leaves alone)

Decision (owner, 2026-12-02): non-AMD code is **not deleted**. Deleting it
would buy no speed (unused code is never loaded), would turn every future
upstream import into delete/modify conflicts, and would remove reference
implementations this fork actively mines — the DXGI WDDM budget monitor
ported on 2026-12-02 came straight from the Qwen-side `device.cu`.

## Two rules, not one

**Exploring out of scope is encouraged.** Reading, searching and
benchmarking anywhere in the tree is how this fork finds things: the DXGI
monitor, the arch-defaults check, and the hipBLASLt negative result
(Inkling never reads the tuning table; forcing it on measured −28%) all
came from looking outside the target path. Negative results count as
discoveries — record them in the run's SUMMARY or in `docs/` so the same
ground is not re-tested.

**Modifying out of scope is gated.** Code changes stay inside the scope
below. If exploration finds something worth changing outside it, report
the discovery first; widening the change needs the owner's word.

## In scope for changes (the only target: RX 7800 XT / gfx1101, Windows, Inkling 2 Mini)

- `engine/` — the Inkling 2 HIP path (gfx1101-gated changes only)
- `terminal/tools/hip/` — gfx1101 rows/tables only
- `app/`, `terminal/` — upstream imports, minus the archived-chat
  auto-deletion (disabled by fork policy)

## Read freely, change only with a report first

- CUDA / Metal backends and the Qwen engine (`strata.exe` side)
- hipBLASLt / rocBLAS tables for other architectures
  (gfx1030, gfx1100, gfx1103, gfx1150, gfx1151, gfx1200, gfx1201)
- Vision model paths (owner does not use image input)
