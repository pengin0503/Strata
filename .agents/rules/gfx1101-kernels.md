---
trigger: glob
globs: "engine/src/**/*.cu, engine/src/**/*.cpp, engine/src/**/*.hip, engine/src/**/*.h"
description: Protect RX 7800 XT (gfx1101) core HIP/CUDA kernels and enforce strict RDNA 3 safety boundaries.
---

# RX 7800 XT (`gfx1101`) Kernel Guardrails

- Target architecture is **AMD RDNA 3 (`gfx1101`, Wave32)** with 16 GB GDDR6 (624 GB/s) and 64 MB Infinity Cache.
- Do **not** modify protected baseline kernel paths (`engine/src/q4lite/*.cu`, `engine/src/q4lite/*.cpp`, `engine/src/split/`, `engine/src/inkling2/`) unless the user explicitly authorizes a kernel-level experiment on a dedicated branch.
- Preserve **0-SSD invariants** and strict Dual-OS VRAM budgets (`14,848 MiB` Windows 11 WDDM / `15,360 MiB` Ubuntu 24.04 Display / `15,872 MiB` Ubuntu 24.04 Headless iGPU).
- Any new `gfx1101` kernel or XeStrata MIX1 (`mix-s`, `FWHT128 + L=12` trellis) decoder integration must pass A/B decode `tok/s` and `rocm-smi` / `/proc/vmstat` 0-SSD verification before becoming default.
