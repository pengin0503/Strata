# Strata — RX 7800 XT (`gfx1101`) Agent Operating Guide

- **Repository**: `pengin0503/Strata`
- **Primary Branch**: `rx7800xt-opt`
- **Active Stacked PR**: `#24` (`docs/reorganize-rx7800xt-blueprint`, 2026-12-09)
- **Build & Release Scope**: HIP/ROCm `gfx1101` only. Do **not** build CUDA, SYCL, or Metal backends. There are no GitHub Releases or git tags.

## Target Hardware (Stock-Clocked)

- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL / Infinity Cache, 16 GB VRAM)
- **CPU**: AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512, integrated Radeon iGPU)
- **System RAM**: 32 GB DDR5-5600
- **Preferred Ubuntu Target**: Display attached to Ryzen 7 9700X iGPU + **headless RX 7800 XT (`STRATA_HIP_SAFE_CAP_MIB=15872`, `15.50 GiB`)**

## Zero-History Cold-Start Protocol (100% Repo-Backed)

Execute these steps in order at the start of every fresh session before planning or editing code:

1. Run `python3 tools/agy_context_pack.py --compact` (or invoke `/session-resume`).
2. Read `docs/NEXT_ACTION.md` and `docs/RX7800XT_MEASURED_LEDGER.md`.
3. Verify headless GPU isolation on Ubuntu with `bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh` (or `/linux-igpu-headless`).
4. Audit any candidate idea against recorded failures with `python3 tools/agy_dead_end_checker.py` (or `/dead-end-audit`) — **never retry confirmed dead ends** unless a new OS/driver/hardware root-cause delta invalidates the prior failure.
5. Persist verified measurements and handoff state at session close with `python3 tools/agy_session_logger.py` (or `/log-result`).

## Dual-OS Operating Summary (Strictly Separated)

Numeric caps, driver assumptions, and benchmark baselines are **strictly separated by OS** — never merge or cross-apply values between Ubuntu and Windows 11. See `.agents/rules/dual-os-invariants.md` for full enforcement.

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2** (`amdrocm10.2-gfx1101` + `amdrocm-core-sdk10.2-gfx1101`; do not use `amdgpu-install`, which fails because `amdrocm-gfx1101` does not exist; verify `Agent 2 = gfx1101` via `rocminfo`):
  - Native KFD/amdgpu (no WDDM 2s TDR).
  - **Preferred VRAM cap**: `15872 MiB` (`15.50 GiB`) headless (display on Ryzen 7 9700X iGPU; verify with `tools/DETECT-GFX1101-HEADLESS-LINUX.sh`). Fallback cap: `15360 MiB` (`15.00 GiB`) only if display remains on dGPU.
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

## On-Demand Rules, Skills & Helper Tools

### Rules (`.agents/rules/`)
- `.agents/rules/dual-os-invariants.md` (`always_on`) — Dual-OS numeric caps, ROCm 10.2 setup, and shared hard invariants.
- `.agents/rules/gfx1101-kernels.md` (`glob: engine/**`) — RDNA 3 (`gfx1101`) Wave32, MALL, LDS, and HIP kernel constraints.

### Skills
- `/session-resume` — Cold-start context pack and state recovery
- `/linux-igpu-headless` — Ryzen 7 9700X iGPU display + headless RX 7800 XT (`15872 MiB`) bring-up
- `/linux-build` — Build Strata on Ubuntu 24.04.5 LTS with apt ROCm 10.2
- `/linux-bench` — Fixed-baseline benchmarking and KLD verification on Ubuntu
- `/linux-profile` — Native KFD/ROCm kernel and memory profiling on Ubuntu
- `/dead-end-audit` — Check proposals against confirmed dead ends before coding
- `/log-result` — Record verified measurements to the ledger and `PROGRESS.md`
- `/win11-build` — Build Strata on Windows 11 with TheRock ROCm 10.2
- `/win11-bench` — WDDM-safe benchmarking on Windows 11

### Core Helper Tools (`tools/`)
- `tools/agy_context_pack.py` — Compact cold-start context pack and handoff generator
- `tools/DETECT-GFX1101-HEADLESS-LINUX.sh` — Detect 9700X iGPU display vs headless RX 7800 XT (`15872 MiB`)
- `tools/agy_dead_end_checker.py` — Automated dead-end audit against recorded failures
- `tools/agy_session_logger.py` — Structured session & benchmark logger for ledger / `PROGRESS.md`
