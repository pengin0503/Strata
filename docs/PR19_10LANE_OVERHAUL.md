# PR #19: 10-Lane Full-Engine Overhaul (`feat/pr19-10lane-full-engine-overhaul`)

## Target Hardware & Strict Invariants

- **Reference System**: Stock-clocked **AMD Radeon RX 7800 XT** (`gfx1101`, Safe HIP VRAM Cap **`14848 MiB`**) + **AMD Ryzen 7 9700X** (Zen 5, AVX-512) + **32 GB DDR5-5600** on **Windows 11** (MSVC / Clang-CL + ROCm 10.2) and **Linux** (GCC / Clang).
- **Hard Runtime Rules**:
  - `GPU_MAX_HW_QUEUES` **must remain UNSET**.
  - `STRATA_HIP_GRAPH=0` (HIP Graph capture stays disabled).
  - All new switches are **opt-in, default OFF** (`ΔKLD = 0.0`, zero-overhead fast path when OFF).
  - **Fixed-Baseline KLD Policy**:
    - `ΔKLD ≤ 0.001` — **Gold** (`GoldAutoAccept`)
    - `ΔKLD ≤ 0.005` — **Silver** (`SilverAcceptable`)
    - `ΔKLD > 0.005` — **Reject**
  - `ink_*` files are strictly untouched; no GitHub Releases or tags are created.

---

## 10-Lane Architecture Overview

| Lane | Focus Area | CTest Target (when present) |
| :--- | :--- | :--- |
| **Lane 01** | HIP `gfx1101` kernels, Wave32 scheduling, fused GDN & RDNA3 Infinity Cache (MALL) | `pr19_lane01_hip_gfx1101_test` |
| **Lane 02** | 1M-context KV cache budgeting, host DMA & elastic residency | `pr19_lane02_kv_1m_test` |
| **Lane 03** | Mixed cold quantization & Fixed-Baseline KLD gate enforcement | `pr19_lane03_quant_kld_test` |
| **Lane 04** | MoE routing (K1/M2/ReMoE Trust-KL) & Qwen4-27B Dense Day-0 planning | `pr19_lane04_moe_dense_test` |
| **Lane 05** | Zen 5 (Ryzen 7 9700X) CPU expert pool & AVX-512 fast paths | `pr19_lane05_zen5_cpu_test` |
| **Lane 06** | DFlash-2 parallel block-diffusion speculative decoding & MTP | `pr19_lane06_spec_dflash2_test` |
| **Lane 07** | VRAM startup budgeting, Safe HIP Cap (`14848 MiB`) & cold-start latency | `pr19_lane07_vram_startup_test` |
| **Lane 08** | AGY (Neon) benchmark harness, KLD ledger & telemetry ingestion | *(tooling / runner scripts)* |
| **Lane 09** | Desktop / host app wiring & local RLHF integration | *(app / server integration)* |
| **Lane 10** | Build system (`engine/CMakeLists.txt`), Win11 portability, hardened `pr18_runtime_hooks.hpp`, CTest harness & integration tests | `pr19_lane10_full_engine_integration_test` + 7 PR #18 C++17 tests |

### Lane 10 Highlights

1. **Unified CTest Wiring (`engine/CMakeLists.txt`)**:
   - Registers all 7 existing PR #18 C++17 tests (`pr18_pkg_k1_k2_kld_speed_test`, `wave_l_pkg_l1_l2_test`, `wave_m_pkg_m1_m2_test`, `wave_n_pkg_n2_runtime_hooks_test`, `wave_o_pkg_o1_o3_test`, `wave_o_pkg_o2_remoe_test`, `wave_p_pr18_umbrella_test`) and all 8 PR #19 C++17 tests under `STRATA_BUILD_TESTS`.
   - Every target is guarded with `if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/<file>")` so CMake configures cleanly regardless of parallel lane commit order.
   - Applies clean cross-platform C++17 flags (`MSVC` `/W4 /utf-8 /permissive-`, `Clang-CL` `/W4 /utf-8`, `GCC/Clang` `-Wall -Wextra`, optional `STRATA_WERROR`, `_CRT_SECURE_NO_WARNINGS` on Win32, and `Threads::Threads`).
2. **Hardened Unified Runtime Hooks (`engine/include/strata/core/pr18_runtime_hooks.hpp`)**:
   - Thread-safe atomic telemetry counters (`std::atomic<uint64_t>`): `route_hook_calls`, `route_logits_calls`, `mall_pin_hits`, `fallback_triggers`, `context_resize_calls`, `model_load_calls`.
   - Zero-overhead fast path (`is_fast_path_off()`) when `STRATA_PR18_PACK` is unset/`off` and no individual override is enabled (zero mutex locks, zero atomic RMWs, `ΔKLD = 0.0`).
   - Single-line `format_json_telemetry()` helper for direct AGY (Neon) JSONL ingestion.
   - Full API backward compatibility with all PR #18 callers and tests.

---

## Copy-Paste Windows 11 AGY (Neon) Verification Commands

### 1. Enforce Runtime Invariants (PowerShell)

```powershell
# Hard invariants for stock-clocked RX 7800 XT (gfx1101, 14848 MiB Safe HIP Cap)
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HIP_GRAPH = "0"
$env:STRATA_PR18_PACK = "off"   # Switch to "zero_kld", "gold", or "silver" as needed
```

### 2. Configure, Build & Run Full PR #18 + PR #19 CTest Suite (Windows 11 MSVC / Clang-CL)

```powershell
# Configure (CPU/unit test build with strict warnings-as-errors)
cmake -S engine -B build-pr19 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_BUILD_TESTS=ON `
  -DSTRATA_WERROR=ON

# Build PR #18 umbrella + PR #19 Lane 10 integration tests
cmake --build build-pr19 --target `
  wave_n_pkg_n2_runtime_hooks_test `
  wave_p_pr18_umbrella_test `
  pr19_lane10_full_engine_integration_test

# Run all registered PR #18 & PR #19 CTest targets
ctest --test-dir build-pr19 -R "^(pr18_|wave_[lmno]|wave_p_|pr19_lane)" --output-on-failure
```

### 3. Standalone Fast Compile & Run (Clang-CL on Windows 11 or `g++` on Linux/WSL)

```powershell
# Windows 11 (clang-cl)
clang-cl /std:c++17 /O2 /W4 /WX /EHsc /utf-8 /D_CRT_SECURE_NO_WARNINGS `
  /I engine/include /I engine/include/strata/core `
  engine/tests/pr19_lane10_full_engine_integration_test.cpp `
  /Fe:build-pr19-lane10.exe
.\build-pr19-lane10.exe
```

```bash
# Linux / WSL (g++)
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -Iengine/include -Iengine/include/strata/core \
  engine/tests/wave_p_pr18_umbrella_test.cpp -o /tmp/wave_p_umbrella && /tmp/wave_p_umbrella

g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -Iengine/include -Iengine/include/strata/core \
  engine/tests/pr19_lane10_full_engine_integration_test.cpp -o /tmp/pr19_lane10 && /tmp/pr19_lane10
```

### 4. AGY (Neon) Pack Mode Sweep (`off` → `zero_kld` → `gold` → `silver`)

```powershell
foreach ($mode in @("off", "zero_kld", "gold", "silver")) {
    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
    $env:STRATA_HIP_GRAPH = "0"
    $env:STRATA_PR18_PACK = $mode
    Write-Host "=== Verifying STRATA_PR18_PACK=$mode ==="
    ctest --test-dir build-pr19 -R "^(wave_p_pr18_umbrella_test|pr19_lane10_full_engine_integration_test)$" --output-on-failure
}
```
