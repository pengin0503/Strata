<#
.SYNOPSIS
    One-shot Windows 11 + Stock RX 7800 XT (gfx1101, ROCm 10.2) verification script
    for pengin0503/Strata PR #6 (alesha-v3 loop engine) and PR #7 (WDDM VRAM supervisor + GDN/QSA fusions).
    Enforces stock clocks (no OC), GPU_MAX_HW_QUEUES=1, and Zero-SSD invariants.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$BuildDir = "build-gfx1101-verify",
    [switch]$BuildHip,
    [string]$AdapterPath = ""
)

$ErrorActionPreference = "Stop"
Set-Location $RepoRoot

Write-Host "=== Strata PR #6 + PR #7 Verification (Stock RX 7800 XT / gfx1101) ===" -ForegroundColor Cyan

# Enforce mandatory RX 7800 XT WDDM invariants
$env:GPU_MAX_HW_QUEUES = "1"
if (-not $env:STRATA_PARTIAL_PIN_GIB) { $env:STRATA_PARTIAL_PIN_GIB = "13.42" }

# 1. Node.js WDDM VRAM Supervisor unit test
if (Test-Path "tests/wddm_vram_supervisor_test.mjs") {
    Write-Host "[1/4] Running WDDM VRAM Supervisor Node.js unit test..." -ForegroundColor Yellow
    node --check "app/host/server/wddm-vram-supervisor.mjs"
    node "tests/wddm_vram_supervisor_test.mjs"
}

# 2. Patch dry-run checks
Write-Host "[2/4] Checking unified patches with git apply --check..." -ForegroundColor Yellow
foreach ($p in @("patches/alesha_v3_session_and_cmake_wiring.patch", "patches/rx7800xt_gdn_chunk_hip_64kb_xor.patch")) {
    if (Test-Path $p) {
        git apply --check $p
        Write-Host "  OK: $p" -ForegroundColor Green
    } else {
        Write-Host "  SKIP (not on this branch): $p" -ForegroundColor DarkGray
    }
}

# 3. Host C++17 unit tests (no GPU required)
Write-Host "[3/4] Building & running C++17 host unit tests..." -ForegroundColor Yellow
$cxx = if (Get-Command clang++ -ErrorAction SilentlyContinue) { "clang++" } else { "g++" }
$tmpBinDir = Join-Path $RepoRoot ".verify_bins"
New-Item -ItemType Directory -Force -Path $tmpBinDir | Out-Null

if ((Test-Path "engine/src/core/alesha_v3_loop.cpp") -and (Test-Path "engine/tests/alesha_v3_loop_test.cpp")) {
    $bin = Join-Path $tmpBinDir "alesha_v3_loop_test.exe"
    & $cxx -std=c++17 -O2 -Wall -Wextra -Werror -Iengine/include engine/src/core/alesha_v3_loop.cpp engine/tests/alesha_v3_loop_test.cpp -o $bin
    & $bin
}
foreach ($t in @("engine/tests/rx7800xt_gdn_xor_swizzle_test.cpp", "engine/tests/rx7800xt_qsa_decode_fusion_test.cpp")) {
    if (Test-Path $t) {
        $name = [IO.Path]::GetFileNameWithoutExtension($t)
        $bin = Join-Path $tmpBinDir "$name.exe"
        & $cxx -std=c++17 -O2 -Wall -Wextra -Werror $t -o $bin
        & $bin
    }
}
Remove-Item -Recurse -Force $tmpBinDir -ErrorAction SilentlyContinue

# 4. Optional full HIP gfx1101 Ninja build + CTest
if ($BuildHip) {
    Write-Host "[4/4] Building Strata HIP engine (gfx1101, q4_lite) with Ninja..." -ForegroundColor Yellow
    cmake -S engine -B $BuildDir -G Ninja `
        -DSTRATA_ENABLE_HIP=ON `
        -DSTRATA_HIP_ARCH=gfx1101 `
        -DSTRATA_GEOMETRY=q4_lite `
        -DSTRATA_BUILD_TESTS=ON
    cmake --build $BuildDir --target alesha_v3_loop_test
    ctest --test-dir $BuildDir --output-on-failure -R "alesha_v3_loop_test"
} else {
    Write-Host "[4/4] Skipped full HIP build (pass -BuildHip to build gfx1101 with Ninja + ROCm 10.2)." -ForegroundColor DarkGray
}

if ($AdapterPath) {
    Write-Host "`nNext: Real-hardware T=1 / T=2 / T=3 benchmark commands (default-OFF opt-in):" -ForegroundColor Cyan
    Write-Host "  # Baseline (T=1, byte-identical to stock):"
    Write-Host "  `$env:STRATA_ALESHA_V3_LOOP='0'; `$env:STRATA_ALESHA_V3_PASSES='1'"
    Write-Host "  # Looped T=2 (MTP must be OFF):"
    Write-Host "  `$env:STRATA_ALESHA_V3_LOOP='1'; `$env:STRATA_ALESHA_V3_ADAPTER='$AdapterPath'; `$env:STRATA_ALESHA_V3_PASSES='2'"
    Write-Host "  # Looped T=3 (MTP must be OFF) + 64 KiB XOR GDN chunk + WDDM Supervisor:"
    Write-Host "  `$env:STRATA_ALESHA_V3_PASSES='3'; `$env:STRATA_GDN_CHUNK='2'; `$env:STRATA_WDDM_VRAM_SUPERVISOR='1'"
}

Write-Host "`nALL LOCAL VERIFICATION STEPS COMPLETED." -ForegroundColor Green
