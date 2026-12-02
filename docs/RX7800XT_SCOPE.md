# Fork scope — what this fork works on (and what it leaves alone)

Decision (owner, 2026-12-02): non-AMD code is **not deleted**. Deleting it
would buy no speed (unused code is never loaded), would turn every future
upstream import into delete/modify conflicts, and would remove reference
implementations this fork actively mines — the DXGI WDDM budget monitor
ported on 2026-12-02 came straight from the Qwen-side `device.cu`.
Out-of-scope paths are handled by **ignoring** them, not removing them.

## In scope (the only target: RX 7800 XT / gfx1101, Windows, Inkling 2 Mini)

- `engine/` — the Inkling 2 HIP path (gfx1101-gated changes only)
- `terminal/tools/hip/` — gfx1101 rows/tables only
- `app/`, `terminal/` — upstream imports, minus the archived-chat
  auto-deletion (disabled by fork policy)

## Out of scope (leave untouched; read-only as reference is fine)

- CUDA / Metal backends and the Qwen engine (`strata.exe` side)
- hipBLASLt / rocBLAS tables for other architectures
  (gfx1030, gfx1100, gfx1103, gfx1150, gfx1151, gfx1200, gfx1201)
- Vision model paths (owner does not use image input)

If a change seems to require touching an out-of-scope path, stop and
report instead of widening the change.
