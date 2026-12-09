# RX 7800 XT Wave 5 Auto-Pipeline & `~/Strata` Bring-Up Guide

**Last Updated**: `2026-12-09`  
**Default Ubuntu Repo Path**: `~/Strata` (branch `docs/reorganize-rx7800xt-blueprint`, PR #24)  
**Target Topology**: **ASUS TUF GAMING B650-PLUS WIFI** rear DisplayPort 1.4 (Ryzen 7 9700X iGPU, permanent non-gaming desktop) + **headless RX 7800 XT (`15872 MiB` / `15.50 GiB`)**

---

## 1. Zero-to-Benchmark Bring-Up on Ubuntu 24.04.5 LTS (`~/Strata`)

Once the DisplayPort cable is permanently routed to the **ASUS TUF GAMING B650-PLUS WIFI** rear DP 1.4 port (see [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md)), run:

```bash
# 1. Clone & checkout PR #24 branch
git clone https://github.com/pengin0503/Strata.git ~/Strata
cd ~/Strata
git checkout docs/reorganize-rx7800xt-blueprint

# 2. Configure strict 0-SSD sysctl + 2 MiB HugePages + mlock unlimited
bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --dry-run
sudo bash tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh --apply

# 3. Mount Windows K:\Models read-only & run cold-start bootstrap
bash tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh
bash tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh
```

> You can also preview the full bring-up sequence anytime via `bash tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh --dry-run`.

---

## 2. Host Memory & HugePages (`SETUP-LINUX-ZERO-SSD-SYSCTL.sh`)

To guarantee zero SSD paging (`0-SSD`) and fast DMA transfers across 32 GB DDR5-5600 RAM:

| Parameter | Value | Purpose |
| :--- | :---: | :--- |
| `vm.swappiness` | `0` | Prevents kernel swapping of host KV/MTP buffers |
| `swapoff -a` | `SwapTotal=0` | Enforces strict `0 B` SSD spill |
| `vm.nr_hugepages` | `2048` (`4096 MiB` of 2 MiB pages) | Reduces TLB misses for pinned host buffers |
| `memlock` (`limits.d`) | `unlimited` | Enables `mlock` for model/KV residency without paging |

Verify immediately after applying:

```bash
bash tools/ZERO-SPILL-AUDIT-LINUX.sh --json
```

---

## 3. Unified Priority 1→5 Pipeline & Automatic Ledger Snippet

Run all 5 priorities in sequence (or dry-run first) using `tools/agy_priority_pipeline_runner.py` (or `/linux-day1-pipeline`):

```bash
# Safe hardware-free dry-run
python3 tools/agy_priority_pipeline_runner.py --dry-run --format markdown

# Live headless RX 7800 XT (15872 MiB) execution
python3 tools/agy_priority_pipeline_runner.py \
  --execute \
  --vram-cap-mib 15872 \
  --format markdown \
  --write-ledger-snippet /tmp/strata_day1_ledger.md
```

The runner automatically chains:
1. **Priority 1**: `ROCM-ENV-DOCTOR-LINUX.sh`, `DETECT-GFX1101-HEADLESS-LINUX.sh`, `ZERO-SPILL-AUDIT-LINUX.sh`
2. **Priority 2–4**: `LINUX-DAY1-FULL-SUITE.sh --stage all` + `agy_bottleneck_hunter.py`
3. **Priority 5**: `LINUX-LONGCTX-NEEDLE-BENCH.sh` (`96K`/`192K`/`256K` + Needle `3/3`)
4. **PR #24 Gate**: `agy_pr24_readiness_report.py` + ready-to-append Markdown snippet for `docs/RX7800XT_MEASURED_LEDGER.md` and `PROGRESS.md`.

---

## 4. Related Guides

- [`NEXT_ACTION.md`](NEXT_ACTION.md) — Dual-OS authoritative runbook & preserved Win11 `2026-12-07` records
- [`ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md`](ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md) — ASUS B650 TUF BIOS & permanent DP 1.4 wiring
- [`WIN11_TO_LINUX_TOOL_MATRIX.md`](WIN11_TO_LINUX_TOOL_MATRIX.md) — 98 reusable `.py` tools + Wave 1–4 `.sh` ports
