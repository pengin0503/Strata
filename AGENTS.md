# Strata — RX 7800 XT (`gfx1101`) Agent Operating Guide

- **Repository**: `pengin0503/Strata`
- **Primary Branch**: `rx7800xt-opt`
- **Active Stacked PR**: `#24` (`docs/reorganize-rx7800xt-blueprint`, 2026-12-09)
- **Build & Release Scope**: HIP/ROCm `gfx1101` only. Do **not** build CUDA, SYCL, or Metal backends. There are no GitHub Releases or git tags.

## Target Hardware (Stock-Clocked)

- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL / Infinity Cache, 16 GB VRAM)
- **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512)
- **System RAM**: 32 GB DDR5-5600

## Zero-History Cold-Start Protocol

Execute these steps in order at the start of every fresh session before planning or editing code:

1. Run `python3 tools/agy_context_pack.py --compact` (or invoke `/session-resume`).
2. Read `docs/NEXT_ACTION.md` and `docs/RX7800XT_MEASURED_LEDGER.md`.
3. Audit any candidate idea against recorded failures (use `/dead-end-audit`) — **never retry confirmed dead ends** unless a new OS/driver/hardware root-cause delta invalidates the prior failure.

## Dual-OS Operating Summary (Strictly Separated)

Numeric caps, driver assumptions, and benchmark baselines are **strictly separated by OS** — never merge or cross-apply values between Ubuntu and Windows 11. See `.agents/rules/dual-os-invariants.md` for full enforcement.

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2** (`amdrocm10.2-gfx1101` + `amdrocm-core-sdk10.2-gfx1101`; do not use `amdgpu-install`, which fails because `amdrocm-gfx1101` does not exist; verify `Agent 2 = gfx1101` via `rocminfo`):
  - Native KFD/amdgpu (no WDDM 2s TDR).
  - VRAM cap: `15360 MiB` (`15.00 GiB`) with display on dGPU; `15872 MiB` (`15.50 GiB`) headless (display on 9700X iGPU).
  - `STRATA_HIP_GRAPH`: opt-in A/B testable (`0` vs `1`).
  - Host memory: `vm.swappiness=0`, Swap=`0`, 2 MiB HugePages / `mlock`.
  - Models: read-only mount of Windows NTFS `K:\Models` (`nvme1n1`) at `/mnt/win-k-models`.
- **Windows 11 + TheRock ROCm 10.2** (`K:\Strata\.rocm-win`):
  - WDDM safe VRAM cap: `STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`).
  - `STRATA_HIP_GRAPH=0` (`STRATA_MTP_HIP_GRAPH` decoupled); `GPU_MAX_HW_QUEUES` UNSET; `HSA_OVERRIDE_GFX_VERSION` UNSET.
  - Graceful process exit only — never use `taskkill /F`.

## Shared Hard Invariants

- **Zero SSD Spill**: Strict `0 B` SSD spill; keep `STRATA_DRIVE_TEMP` UNSET.
- **Precision Locks**: `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0`.
- **Gated Optimizations**: Every new optimization defaults **OFF** until proven faster on real `gfx1101` hardware and passing the fixed-baseline KLD gate (`ΔKLD = 0` exact; non-exact Gold `<= 0.001`, Silver `<= 0.005`, hard cap `0.006`).
- **Protected Paths**: Leave `engine/src/split/` and `engine/src/inkling2/` untouched. Never delete `docs/bench-results/`, `docs/history/`, `docs/research/`, or `PROGRESS.md`.

## On-Demand Rules & Skills Catalog

### Rules (`.agents/rules/`)
- `.agents/rules/dual-os-invariants.md` (`always_on`) — Dual-OS numeric caps, ROCm 10.2 setup, and shared hard invariants.
- `.agents/rules/gfx1101-kernels.md` (`glob: engine/**`) — RDNA 3 (`gfx1101`) Wave32, MALL, LDS, and HIP kernel constraints.

### Skills
- `/session-resume` — Cold-start context pack and state recovery
- `/linux-build` — Build Strata on Ubuntu 24.04.5 LTS with apt ROCm 10.2
- `/linux-bench` — Fixed-baseline benchmarking and KLD verification on Ubuntu
- `/linux-profile` — Native KFD/ROCm kernel and memory profiling on Ubuntu
- `/dead-end-audit` — Check proposals against confirmed dead ends before coding
- `/log-result` — Record verified measurements to the ledger and `PROGRESS.md`
- `/win11-build` — Build Strata on Windows 11 with TheRock ROCm 10.2
- `/win11-bench` — WDDM-safe benchmarking on Windows 11
