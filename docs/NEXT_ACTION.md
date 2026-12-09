# Next Action — RX 7800 XT (`gfx1101`) Dual-OS Authoritative Runbook

**Last Updated**: `2026-12-09`
**Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM) + AMD Ryzen 7 9700X (with iGPU)
**Preferred Ubuntu Target**: Ryzen 7 9700X iGPU display + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)**
**Active Stacked PR**: **PR #24** (`docs/reorganize-rx7800xt-blueprint` → `rx7800xt-opt`)
**CI Status**: `RX 7800 XT Hardware-Free Invariants CI` **100% PASS**
**Primary Model Focus**: Qwen 4 (`Qwen4-35B-A3B`) under strict **0-SSD** invariants (zero SSD paging / zero spill to disk)

> **Cold-Start Entry Point**: Starting a fresh Google Antigravity (`agy`) session on Ubuntu with zero prior chat history? Start with [`AGENTS.md`](../AGENTS.md), run `python3 tools/agy_context_pack.py --compact` (or `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`), and follow this runbook. For copy-paste Japanese prompts, see [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md). For 9700X iGPU headless wiring and bring-up, see [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md).

## 1. Strictly Separated OS VRAM Profiles (Never Mix Across OSes)

Every benchmark, build, and runtime check MUST declare its OS profile explicitly. Never reuse a Linux VRAM cap on Windows WDDM, and never benchmark Linux under the conservative Windows WDDM cap unless running a controlled A/B comparison.

| OS Profile | Driver / Runtime | Display Output | `STRATA_HIP_SAFE_CAP_MIB` | Effective Cap | `STRATA_HIP_GRAPH` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (WDDM)** | TheRock ROCm 10.2 | RX 7800 XT (dGPU) | **`14848`** | `14.50 GiB` | `0` (WDDM blocked) | Verified baseline (`2026-12-07`) |
| **Ubuntu 24.04.5 LTS (KFD, Headless dGPU)** | apt ROCm 10.2 (`gfx1101`) | Ryzen 7 9700X iGPU | **`15872`** | `15.50 GiB` | `0` (baseline) → **`1` (A/B target)** | **Preferred Active Day-1 Target (`2026-12-09`)** |
| **Ubuntu 24.04.5 LTS (KFD, dGPU Display)** | apt ROCm 10.2 (`gfx1101`) | RX 7800 XT (dGPU) | **`15360`** | `15.00 GiB` | `0` (baseline) → `1` (opt-in) | Fallback if display remains on dGPU |

## 2. Preserved Windows 11 Verified Records (`2026-12-07` — Authoritative Win11 Baseline)

All Windows 11 numbers below remain the authoritative WDDM reference for Linux A/B delta evaluation. Do not overwrite or discard these records when adding Linux measurements.

### Local Windows Paths (Preserved)
- **Repository Root**: `K:\Strata`
- **Qwen 4 PR20 Model Directory**: `D:\Models\Qwen4-35B-A3B-PR20`
- **Qwen 4 Strata IQ3_S Directory**: `K:\Qwen4-35B-A3B\strata-iq3s`

### Current Records (`STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_HIP_GRAPH=0`, `0-SSD`)

- **`IQ3_XXS` 32K decode**: `ja 126.42 tok/s` (no LoRA) / `109.73 tok/s` (GPU LoRA) | `code 161.03 tok/s` (GPU LoRA)
- **`IQ3_XXS` + GPU LoRA 16K prefill**: `3,904.19 tok/s` (chunk `4,092.4`), post-prefill decode `87.21 tok/s`
- **`UD-IQ3_S` 32K/96K/192K**: `ja 118.00 / code 143.47`, `p16k 4,152`, `96K 3,732 (needle 3/3)`, `192K 3,271 (needle 3/3)`
- **40-layer verify window anchor (Win11)**: `~11.86–12.01 ms/round` (GDN / QSA / MoE / `lm_head` / MTP `3.0 ms/round`)

| Quant / Configuration | Context / Workload | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **`IQ3_XXS`** (no LoRA) | 32K decode (`ja`) | **`126.42 tok/s`** | Peak Win11 Japanese decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`ja`) | **`109.73 tok/s`** | GPU-resident LoRA active |
| **`IQ3_XXS`** + GPU LoRA | 32K decode (`code`) | **`161.03 tok/s`** | Peak Win11 code decode baseline |
| **`IQ3_XXS`** + GPU LoRA | 16K prefill (`p16k`) | **`3,904.19 tok/s`** (chunk **`4,092.4`**) | Post-prefill decode: **`87.21 tok/s`** |
| **`UD-IQ3_S`** | 32K decode (`ja` / `code`) | **`ja 118.00 tok/s` / `code 143.47 tok/s`** | Full 32K reference |
| **`UD-IQ3_S`** | 16K prefill (`p16k`) | **`4,152 tok/s`** | Win11 WDDM reference |
| **`UD-IQ3_S`** | 96K prefill + needle | **`3,732 tok/s`** (**needle `3/3`**) | 0-SSD verified |
| **`UD-IQ3_S`** | 192K prefill + needle | **`3,271 tok/s`** (**needle `3/3`**) | 0-SSD verified |

Full historical detail: [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) and [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

## 3. Ubuntu 24.04.5 LTS + apt ROCm 10.2 Environment (`2026-12-09`)

### Verified Stack
- **OS**: Ubuntu 24.04.5 LTS (Dual-boot alongside Windows 11)
- **ROCm Distribution**: apt ROCm 10.2 packages (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`; never run `amdgpu-install`)
- **GPU Detection**: `rocminfo` confirms **`Agent 2 = gfx1101`** (AMD Radeon RX 7800 XT)
- **Preferred Display Topology**: Monitor connected to motherboard HDMI/DP (Ryzen 7 9700X iGPU) so RX 7800 XT runs **headless** at `15872 MiB` (`15.50 GiB`, `+512 MiB` over dGPU display / `+1,024 MiB` over Win11 WDDM)
- **Shared Model Storage (Read-Only NTFS)**:
  - Windows `K:\Models` (`nvme1n1`) mounted **read-only** at `/mnt/win-k-models`
  - Mount script: `tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh`
  - **Safety Rule**: Never mount the Windows NTFS volume read-write while Windows Fast Startup / hibernation could exist; always use the read-only helper script.

### Pre-Flight Verification Commands (Linux)
```bash
# 1. One-click cold-start bootstrap (iGPU headless check, ROCm 10.2, RO mount, context pack)
bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh

# 2. Verify 9700X iGPU display + headless RX 7800 XT (15872 MiB) & ROCm Agent 2 = gfx1101
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
rocminfo | grep -E "Agent [0-9]|Name:|Marketing Name:"

# 3. Verify branch & hardware-free invariants before benchmarking
git status -sb
python3 tools/check_links.py
```

Detailed Linux setup guides: [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) and [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md).

## 4. Next Action Queue — Ubuntu Day-1 Priority Optimization (Qwen 4 Focus)

Execute in strict numerical order. Audit any new optimization idea with `python3 tools/agy_dead_end_checker.py` before running, and log every verified run (command, commit SHA, OS profile, `STRATA_HIP_SAFE_CAP_MIB`, `STRATA_HIP_GRAPH`, tok/s, needle score, and `0-SSD` confirmation) via `python3 tools/agy_session_logger.py` into [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md).

1. **Priority 1 — 9700X iGPU Headless Bring-Up (`15872 MiB`) + `AGY-LINUX-ONECLICK-BOOTSTRAP.sh`**: Follow [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) to route display output through the Ryzen 7 9700X iGPU, confirm headless RX 7800 XT (`15872 MiB` / `15.50 GiB`) via `bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh`, and run `bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh` (verifies `Agent 2 = gfx1101`, read-only `/mnt/win-k-models` mount, `0-SSD` settings, and repo context pack).
2. **Priority 2 — First-Boot Linux Headless Baseline vs. Win11 A/B (`15872 MiB`, `0-SSD`)**: Run `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` and `tools/rx7800xt_dual_os_ab.py` under `STRATA_HIP_SAFE_CAP_MIB=15872`, `STRATA_HIP_GRAPH=0`, verifying `0-SSD` and comparing against preserved Win11 `2026-12-07` baselines (`ja 126.42 / 109.73`, `code 161.03`, `p16k 3,904.19`, decode `87.21`).
3. **Priority 3 — `ROCM-HIPGRAPH-AB-LINUX.sh` (`STRATA_HIP_GRAPH=0` vs `1`)**: Unlock native KFD HIP Graph capture/replay (blocked on Win11 WDDM) by running `bash tools/ROCM-HIPGRAPH-AB-LINUX.sh` under headless `15872 MiB`, toggling only `STRATA_HIP_GRAPH=0` vs `1` with fixed-baseline KLD parity and `0-SSD` verification.
4. **Priority 4 — `rocm_verify_window_profiler.py` (`rocprofv3` 40-Layer Breakdown)**: Run `python3 tools/rocm_verify_window_profiler.py` (`rocprofv3`) to break down the 40-layer verify window (`GDN` / `QSA` / `MoE` / `lm_head` / `MTP`; Win11 anchor `~11.86–12.01 ms/round`, MTP `3.0 ms/round`) and rank the top wall-clock hotspots for next-wave kernel optimization.
5. **Priority 5 — Long-Context 96K / 192K / 256K VRAM-Fast + Needle `3/3` under `15872 MiB`**: Validate `IQ3_XXS + PLE Q5_1 + GPU LoRA` (and `UD-IQ3_S` parity) across `96K`, `192K`, and `256K` under headless `15872 MiB` (`+512 MiB` over dGPU-display / `+1,024 MiB` over Win11 WDDM) with strict `0-SSD` and exact needle `3/3`.

## 5. Authoritative References (Verified Links)

- [`AGENTS.md`](../AGENTS.md) — Repo-wide agent contract, invariants, and workflow rules
- [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](AGY_LINUX_COLDSTART_PLAYBOOK.md) — Zero-history Japanese/English cold-start prompts
- [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) — Ryzen 7 9700X iGPU display + headless RX 7800 XT (`15872 MiB`) guide
- [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) — Canonical Win11 & Linux benchmark ledger
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 setup & dual-OS guide
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Preserved Win11 `2026-12-07` milestone summary
