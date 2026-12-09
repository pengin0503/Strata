# AGY Last Handoff

- **Timestamp (UTC)**: `2026-12-09T08:05:11+00:00`
- **Repository**: `/home/pengin0503/Strata`

## Git State
- **Available**: `True`
- **Branch**: `docs/reorganize-rx7800xt-blueprint`
- **HEAD**: `cf89d56bc`
- **Dirty Files**: `7`
- **Recent Commits**:
  - `cf89d56bc perf(rx7800xt): RDNA3 v_mad_u32_u24+v_sad_u8, coalesced u5/u3, deferred shuffles (lm_head 548 GB/s), dual-stream MoE -> 63.09 tok/s 1-tok`
  - `43f8df4c5 perf(rx7800xt): fused BF16 HC + 32-bit u5 loads + 40L HIP Graph in strata-mix (42.5 -> 50.4 tok/s, 1-tok)`
  - `7362254f7 feat(rx7800xt): end-to-end native strata-mix text generation for Qwen4-35B-A3B-mix-s (100% VRAM, 1.5s load, 0-SSD)`
  - `9ac2f8efb feat(rx7800xt): add batched top-8 MIX1 MoE, i8 lm_head, and 40-layer elastic VRAM Mix1GpuModel`
  - `1d47af073 feat(rx7800xt): resolve PR #24 Gates 1-3 and add native gfx1101 MIX1 (mix-s) reader & Wave32 HIP kernel`

## OS Profile
- **Profile ID**: `linux-display` (simulated: `False`)
- **Platform**: Ubuntu 24.04.5 LTS (Display) (ROCm KFD native)
- **Safe VRAM Cap**: `STRATA_HIP_SAFE_CAP_MIB=15360` (15.00 GiB)
- **HIP Graph Policy**: `STRATA_HIP_GRAPH=opt-in A/B`
- **Note**: KFD native memory management with desktop compositor VRAM reserve (~1.00 GiB).
- **Note**: STRATA_HIP_GRAPH is opt-in A/B only (default OFF, requires KLD gate).

## Linux Live Probes
- **ROCm**: available=`True`, hipcc=`/usr/bin/hipcc`, dirs=`['/opt/rocm']`
- **Model Mount (`/mnt/win-k-models`)**: mounted=`False`, read_only=`False`, fstype=`None`
- **Swap (0-SSD Check)**: ok=`False`, swappiness=`0`, active_swaps=`['/swap.img']`

## Hard Invariants
- **0-SSD**: Zero SSD swap, zero pagefile spill, zero disk-backed KV/weight offload.
- **GPU_MAX_HW_QUEUES**: Must remain UNSET (do not export or override in launch scripts).
- **STRATA_HC_Q8=0**: Keep disabled (0); do not re-enable without fresh quality sign-off.
- **STRATA_KV_FP8=0**: Keep disabled (0); do not re-enable without fresh quality sign-off.
- **Protected Paths**: engine/src/split/ and engine/src/inkling2/ must remain untouched.
- **Opt-in + KLD Gate**: New optimizations default OFF (opt-in) and must pass the KLD gate.

## Current Records
- **Repository Root**: `K:\Strata`
- **Qwen 4 PR20 Model Directory**: `D:\Models\Qwen4-35B-A3B-PR20`
- **Qwen 4 Strata IQ3_S Directory**: `K:\Qwen4-35B-A3B\strata-iq3s`
- **`IQ3_XXS` 32K decode**: `ja 126.42 tok/s` (no LoRA) / `109.73 tok/s` (GPU LoRA) | `code 161.03 tok/s` (GPU LoRA)
- **`IQ3_XXS` + GPU LoRA 16K prefill**: `3,904.19 tok/s` (chunk `4,092.4`), post-prefill decode `87.21 tok/s`
- **`UD-IQ3_S` 32K/96K/192K**: `ja 118.00 / code 143.47`, `p16k 4,152`, `96K 3,732 (needle 3/3)`, `192K 3,271 (needle 3/3)`
- **40-layer verify window anchor (Win11)**: `~11.86–12.01 ms/round` (GDN / QSA / MoE / `lm_head` / MTP `3.0 ms/round`)

## Next Action Queue
- **Priority 1 — 9700X iGPU Headless Bring-Up (`15872 MiB`) + `SETUP-LINUX-ZERO-SSD-SYSCTL.sh` + `BUILD-STRATA-LINUX-ROCM102.sh`**: Route DP 1.4 permanently through the **ASUS TUF GAMING B650-PLUS WIFI** rear port (`Integrated Graphics = Force`, `UMA = 512M`), check `amd-smi`/`sensors`/`rocprofv3` via `tools/CHECK-TELEMETRY-DEPS-LINUX.sh`, apply `0-SSD` `sysctl`/HugePages/`mlock`, build `gfx1101`, confirm headless `15872 MiB`, and run `tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh`.
- **Priority 2 — First-Boot Linux Headless Baseline vs. Win11 A/B (`15872 MiB`, `0-SSD`)**: Run `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh`, `tools/BENCH-MULTITURN-20T-LINUX.sh`, and `tools/linux_vs_win11_ab_reporter.py` under `STRATA_HIP_SAFE_CAP_MIB=15872`, `STRATA_HIP_GRAPH=0` against preserved Win11 `2026-12-07` baselines (`ja 126.42 / 109.73`, `code 161.03`, `p16k 3,904.19`, decode `87.21`).
- **Priority 3 — `ROCM-HIPGRAPH-AB-LINUX.sh` (`STRATA_HIP_GRAPH=0` vs `1`) + `TUNE-HIPBLASLT-SAFE-LINUX.sh`**: Unlock native KFD HIP Graph capture/replay and safe `hipBLASLt` tuning under headless `15872 MiB` with `tools/agy_kld_regression_guard.py` (`KLD <= 0.006`, Needle `3/3`, `0-SSD`).
- **Priority 4 — `agy_bottleneck_hunter.py` + `rocm_verify_window_profiler.py` + `rocm_power_thermal_cost.py`**: Profile the 40-layer verify window (`GDN` / `QSA` / `MoE` / `lm_head` / `MTP`; Win11 anchor `~11.86–12.01 ms/round`), run `/linux-bottleneck-hunt` to rank optimization keys, verify 10-minute stability via `tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`, and record `amd-smi` + `sensors -j` thermals and `31 JPY/kWh` electricity cost.
- **Priority 5 — `LINUX-LONGCTX-NEEDLE-BENCH.sh` (`96K / 192K / 256K` VRAM-Fast + Needle `3/3`)**: Validate `IQ3_XXS + PLE Q5_1 + GPU LoRA` and `UD-IQ3_S` across `96K`, `192K`, and `256K` under headless `15872 MiB` with `/proc/vmstat` `0-SSD` and Needle `3/3`.

## Confirmed Dead Ends
- **`STRATA_QSA_SEL_BATCH=64`** | `ja` decode **-8.04%**, `code` **-3.19%** | **REJECTED** (Wave 15 followup). Keep default OFF.
- **`STRATA_L2_PF=2`** | `+0.26 tok/s` (noise), `KLD = 0.006608` (> 0.004) | **REJECTED** (Wave 15). Also `const volatile` bypasses RDNA3 MALL (`glc=1 dlc=1`); test `STRATA_L2_PF=3` instead.
- PR #10 Wave 3–4 kernels: **Measured & rejected/reverted in Steps 11–12** (see Section 6).
- **CONFIRMED REJECTED / DO-NOT-RETRY (measured slower on RX 7800 XT):**
- **Rejected**: `mix_mad1_gemv_batch_kernel` `CHUNK_ROWS=16` for `T=2,3` regressed Code `--spec 2` `96.47 → 86.91 tok/s` (occupancy drop); reverted to `CHUNK_ROWS=8`.

## Available Skills
- `dead-end-audit` (`.agents/skills/dead-end-audit`): Mandatory pre-flight audit BEFORE implementing, toggling, or benchmarking any new Strata RX 7800 XT optimization hypothesis. Checks historical ledgers, permanent dead ends, and OS-specific failure boundaries so zero-history agy sessions never waste GPU time retrying confirmed regressions.
- `linux-bench` (`.agents/skills/linux-bench`): Run reproducible RX 7800 XT A/B benchmarks, long-context needle tests, and fixed-baseline KLD verification on Ubuntu 24.04.5 LTS + ROCm 10.2 (gfx1101) for Qwen4-35B-A3B (IQ3_XXS + PLE Q5_1 + GPU LoRA) with zero prior chat history.
- `linux-bottleneck-hunt` (`.agents/skills/linux-bottleneck-hunt`): Hunt RX 7800 XT (gfx1101) kernel bottlenecks and optimization keys on Ubuntu 24.04.5 LTS + ROCm 10.2 by combining rocprofv3 traces, agy_bottleneck_hunter.py, agy_dead_end_checker.py, and Strata's 98 cross-platform Python analysis tools.
- `linux-build` (`.agents/skills/linux-build`): Configure, build, and smoke-test `strata` and `strata-q4-lite` on Ubuntu 24.04.5 LTS with apt-installed ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`) targeting AMD Radeon RX 7800 XT (`gfx1101`).
- `linux-day1-pipeline` (`.agents/skills/linux-day1-pipeline`): Execute the unified Priority 1 to Priority 5 Ubuntu 24.04.5 LTS ROCm 10.2 optimization pipeline in ~/Strata, enforce 0-SSD sysctl/HugePages/mlock, hunt bottlenecks, compare against Win11 2026-12-07 records, and emit structured ledger/PROGRESS.md updates.
- `linux-igpu-headless` (`.agents/skills/linux-igpu-headless`): Configure, verify, and benchmark headless Radeon RX 7800 XT (gfx1101) compute with Ryzen 7 9700X iGPU (gfx1036) display offload on Ubuntu 24.04.5 LTS / ROCm 10.2 (15872 MiB safe cap). Trigger whenever working on iGPU, headless, 15872, 9700X, dual-GPU pinning, VRAM reclamation, or ヘッドレス, ディスプレイ移行, iGPU出力, デュアルGPU setups and benchmarks.
- `linux-longctx` (`.agents/skills/linux-longctx`): Run Priority 5 long-context 96K, 192K, and 256K VRAM-Fast + Needle-in-a-Haystack 3/3 verification on Ubuntu 24.04.5 LTS headless RX 7800 XT (15872 MiB) with /proc/vmstat 0-SSD swap guard, KLD regression gate (<= 0.006), and Win11 2026-12-07 A/B comparison. 長文コンテキスト（96K/192K/256K）、ニードル3/3、VRAM-Fast、0-SSD検証、KLD品質ゲートに使用。
- `linux-power-cost` (`.agents/skills/linux-power-cost`): Measure RX 7800 XT (gfx1101) and Ryzen 7 9700X power draw, thermal safety limits, and 31 JPY/kWh electricity cost (JPY/hour, JPY/1M tokens, tok/J) on Ubuntu 24.04.5 LTS + ROCm 10.2 using amd-smi --json/--csv and lm-sensors (sensors -j). 消費電力、温度監視、サーマルゲート、電気代計算（31円/kWh）、tok/J 効率計測に使用。
- `linux-profile` (`.agents/skills/linux-profile`): Profile AMD Radeon RX 7800 XT (gfx1101) HIP kernels on Ubuntu 24.04.5 LTS with ROCm 10.2 using Linux-native rocprofv3 kernel traces, llvm-objdump/readelf VGPR and flat-scratch spill audits, amd-smi and sysfs hwmon telemetry, and 31 JPY/kWh power-efficiency analysis.
- `log-result` (`.agents/skills/log-result`): Record every measured Strata RX 7800 XT benchmark win, neutral result, regression, or dead end across Dual-OS (Ubuntu 24.04.5 LTS and Windows 11), refresh zero-history handoff state, run hardware-free CI, and push safely.
- `rx7800xt-real-hw-autofix` (`.agents/skills/rx7800xt-real-hw-autofix`): Autonomous agy runbook to resolve the remaining real-hardware and upstream-CI gates (LGPL v3 sync, ComposerControls ring wiring, upstream terminal/tools & cpu CMake triage, and mix-s A/B real-hardware verification) on pengin0503/strata-RX7800XT.
- `session-resume` (`.agents/skills/session-resume`): Zero-history cold-start workflow for continuing RX 7800 XT (gfx1101) optimization in pengin0503/Strata across Ubuntu 24.04.5 LTS (ROCm 10.2) and Windows 11. Automatically activates on fresh chats or when the user says "resume", "continue optimization", "pick up where we left off", "cold start", "続きから", "最適化を再開", "チャット履歴なし", or "Linux移行".
- `win11-bench` (`.agents/skills/win11-bench`): Run reproducible A/B benchmarks on RX 7800 XT (Windows 11, ROCm 10.2) for Qwen4-35B-A3B IQ3_XXS and verify speed, VRAM cap, and accuracy gates.
- `win11-build` (`.agents/skills/win11-build`): Build strata.exe or strata-q4-lite.exe on Windows 11 with TheRock ROCm 10.2 (K:\Strata\.rocm-win) and Ninja without DLL or mt.exe errors.
- `zero-config-autotune` (`.agents/skills/zero-config-autotune`): Automatically tune temperature, dynamic 0-SSD context size, prompt-length-adaptive batch size, acceptance-rate-adaptive MTP drafter n, and min-p/top-p/repeat-penalty via tools/strata_zero_config_autotuner.py.
