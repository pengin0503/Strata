# Strata — RX 7800 XT (`gfx1101`) Agent Operating Guide

- **Repository**: `pengin0503/Strata` (Ubuntu default clone: `~/Strata`)
- **Primary Branch**: `rx7800xt-opt`
- **Active Stacked PR**: `#24` (`docs/reorganize-rx7800xt-blueprint`, 2026-12-09)
- **Build & Release Scope**: HIP/ROCm `gfx1101` only. Do **not** build CUDA, SYCL, or Metal backends. There are no GitHub Releases or git tags.

## Target Hardware (Stock-Clocked)

- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL / Infinity Cache, 16 GB VRAM)
- **CPU / Board**: AMD Ryzen 7 9700X (8C/16T Zen 5, iGPU `gfx1036`) on **ASUS TUF GAMING B650-PLUS WIFI**
- **System RAM**: 32 GB DDR5-5600
- **Preferred Ubuntu Target**: Permanent display on 9700X iGPU (board DP 1.4) + **headless RX 7800 XT (`STRATA_HIP_SAFE_CAP_MIB=15872`, `15.50 GiB`)**

## Zero-History Cold-Start Protocol (100% Repo-Backed)

Execute these steps in order at the start of every fresh session before planning or editing code:

1. Run `python3 tools/agy_context_pack.py --compact` (or invoke `/session-resume`).
2. Read `docs/NEXT_ACTION.md` and `docs/RX7800XT_MEASURED_LEDGER.md`.
3. Run `bash tools/ROCM-ENV-DOCTOR-LINUX.sh` and `bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh` (or `/linux-igpu-headless`).
4. Hunt bottlenecks via `python3 tools/agy_bottleneck_hunter.py` (`/linux-bottleneck-hunt`) and screen ideas with `python3 tools/agy_dead_end_checker.py` (`/dead-end-audit`) — **never retry confirmed dead ends**.
5. Run Priority 1→5 via `python3 tools/agy_priority_pipeline_runner.py` (`/linux-day1-pipeline`), validate KLD/Needle/0-SSD with `tools/agy_kld_regression_guard.py`, and log via `tools/agy_session_logger.py`.

## Dual-OS Operating Summary (Strictly Separated)

Numeric caps, driver assumptions, and benchmark baselines are **strictly separated by OS** — never merge or cross-apply values between Ubuntu and Windows 11. See `.agents/rules/dual-os-invariants.md`.

- **Ubuntu 24.04.5 LTS + apt ROCm 10.2** (`amdrocm10.2-gfx1101` + `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`; verify `Agent 2 = gfx1101` via `rocminfo`):
  - Native KFD/amdgpu (no WDDM 2s TDR).
  - **Preferred VRAM cap**: `15872 MiB` (`15.50 GiB`) headless (9700X iGPU display). Fallback: `15360 MiB` (`15.00 GiB`) if display remains on dGPU.
  - `STRATA_HIP_GRAPH`: opt-in A/B testable (`0` vs `1`).
  - Host memory: `vm.swappiness=0`, Swap=`0`, 2 MiB HugePages / `mlock` (`tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh`); models RO-mounted from Windows `K:\Models` (`nvme1n1`) at `/mnt/win-k-models`.
- **Windows 11 + TheRock ROCm 10.2** (`K:\Strata\.rocm-win`):
  - WDDM safe cap: `STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`), `STRATA_HIP_GRAPH=0`, `GPU_MAX_HW_QUEUES` UNSET, `HSA_OVERRIDE_GFX_VERSION` UNSET, graceful exit only (never `taskkill /F`).

## Shared Hard Invariants

- **Zero SSD Spill**: Strict `0 B` SSD spill; keep `STRATA_DRIVE_TEMP` UNSET.
- **Precision Locks**: `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0`.
- **Gated Optimizations**: New optimizations default **OFF** until proven faster on real `gfx1101` hardware and passing the KLD gate (`ΔKLD = 0` exact; Gold `<= 0.001`, Silver `<= 0.005`, hard cap `0.006`) + Needle `3/3`.
- **Protected Paths**: Leave `engine/src/split/` and `engine/src/inkling2/` untouched. Never delete `docs/bench-results/`, `docs/history/`, `docs/research/`, or `PROGRESS.md`.

## On-Demand Rules, Skills & Helper Tools

### Rules (`.agents/rules/`)
- `.agents/rules/dual-os-invariants.md` (`always_on`) — Dual-OS caps, ROCm 10.2 setup, shared invariants.
- `.agents/rules/gfx1101-kernels.md` (`glob: engine/**`) — RDNA 3 (`gfx1101`) Wave32, MALL, LDS, HIP constraints.

### Skills (13)
- `/session-resume` — Cold-start context pack & recovery
- `/linux-igpu-headless` — 9700X iGPU display + headless RX 7800 XT (`15872 MiB`)
- `/linux-day1-pipeline` — End-to-end `~/Strata` Priority 1→5 pipeline, 0-SSD `sysctl`, & ledger sync
- `/linux-build` / `/linux-bench` / `/linux-profile` — Ubuntu ROCm 10.2 build, A/B bench, `rocprofv3`
- `/linux-bottleneck-hunt` — Automated kernel bottleneck & optimization-key hunter (98 reusable `.py` tools + `rocprofv3`)
- `/linux-power-cost` — `amd-smi` + `sensors -j` thermal gate & `31 JPY/kWh` cost
- `/linux-longctx` — Priority 5 `96K/192K/256K` VRAM-Fast + Needle `3/3` + `0-SSD`
- `/dead-end-audit` / `/log-result` — Pre-flight dead-end guard & ledger persistence
- `/win11-build` / `/win11-bench` — Windows 11 WDDM build & safe benchmarking

### Core Helper Tools (`tools/`)
- `tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh` & `tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh` — `~/Strata` bring-up & 0-SSD `sysctl`/HugePages/`mlock`
- `tools/agy_priority_pipeline_runner.py`, `tools/LINUX-DAY1-FULL-SUITE.sh`, `tools/LINUX-LONGCTX-NEEDLE-BENCH.sh` — Priority 1→5 runners
- `tools/ROCM-ENV-DOCTOR-LINUX.sh` & `tools/DETECT-GFX1101-HEADLESS-LINUX.sh` — Env & headless detector
- `tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`, `tools/BENCH-MULTITURN-20T-LINUX.sh`, `tools/ZERO-SPILL-AUDIT-LINUX.sh`, `tools/TUNE-HIPBLASLT-SAFE-LINUX.sh` — Wave 4 Linux ports
- `tools/agy_bottleneck_hunter.py`, `tools/rocm_power_thermal_cost.py`, `tools/linux_vs_win11_ab_reporter.py` — Bottleneck, power/cost & Dual-OS A/B
- `tools/agy_kld_regression_guard.py`, `tools/agy_dead_end_checker.py`, `tools/agy_pr24_readiness_report.py`, `tools/agy_context_pack.py`, `tools/agy_session_logger.py` — Quality, PR #24 & session gates
