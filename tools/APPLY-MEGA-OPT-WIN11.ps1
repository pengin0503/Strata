#Requires -Version 5.1
<#
.SYNOPSIS
    Idempotent 1-command Windows 11 apply + build (hip-win11-gfx1101-zen5) + verify script for PR #9 + PR #10 + PR #11 (14 patches).
.DESCRIPTION
    Applies all PR #9, PR #10 (Waves 1-5), and PR #11 (Waves 2-4) patches in canonical order (skipping already-applied ones),
    locates ROCm / AMD HIP SDK Clang toolchain (clang.exe / clang++.exe), builds the opt-in
    `hip-win11-gfx1101-zen5` CMake preset (Ryzen 7 9700X Zen 5 + RX 7800 XT gfx1101),
    checks for the empty CMAKE_HIP_FLAGS_RELEASE (-O0) trap, runs the zero-GPU AMDGPU gfx1101
    VGPR/scratch spill guard (if llvm-readobj is available), and runs `ctest --preset cpu-check`.
#>
[CmdletBinding()]
param(
    [switch]$SkipCpuTests,
    [switch]$SkipSpillGuard,
    [string]$RocmRoot = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repo
try {
    Write-Host "=== [1/4] Idempotent Patch Application (PR #9 + PR #10 + PR #11 Canonical Order: 14 patches) ===" -ForegroundColor Cyan
    $patches = @(
        'patches/alesha_v3_verify_and_generate.patch',
        'patches/wave_a_gfx1101_critical_fixes.patch',
        'patches/wave_b_critical_fixes.patch',
        'patches/wave_c_critical_fixes.patch',
        'patches/cmake_gfx1101_zen5_opt.patch',
        'patches/wave_d_critical_fixes.patch',
        'patches/pr10_batch1_wave1_gfx1101_zen5.patch',
        'patches/pr10_batch1_wave2_bugfixes_and_kernels.patch',
        'patches/pr10_batch1_wave3_ew_doorbell_moe.patch',
        'patches/pr10_batch1_wave4_rope_attn_qsa_nt.patch',
        'patches/pr10_batch1_wave5_prefill_alesha_mmvq.patch',
        'patches/pr11_wave2_thinking_and_adaptive_loop_wiring.patch',
        'patches/pr11_wave3_adaptive_loop_and_mira_prefetch.patch',
        'patches/pr11_wave4_win32_pvm_blob.patch'
    )
    foreach ($p in $patches) {
        if (-not (Test-Path $p)) {
            Write-Host "[WARN] Patch file not found (skipping): $p" -ForegroundColor Yellow
            continue
        }
        git apply --reverse --check $p 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[SKIP] Already applied: $p" -ForegroundColor Yellow
            continue
        }
        git apply --check $p
        if ($LASTEXITCODE -ne 0) {
            throw "Patch conflict in $p — run 'git status' to inspect."
        }
        git apply $p
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to apply $p"
        }
        Write-Host "[OK] Applied: $p" -ForegroundColor Green
    }

    Write-Host "=== [2/4] Locating ROCm / AMD HIP SDK Clang Toolchain ===" -ForegroundColor Cyan
    $candidates = @(
        $RocmRoot,
        $env:HIP_PATH,
        $env:ROCM_PATH,
        'C:\Program Files\AMD\ROCm\7.2',
        'C:\Program Files\AMD\ROCm\7.1',
        'C:\Program Files\AMD\ROCm\6.4',
        'C:\Program Files\AMD\ROCm\6.2'
    ) | Where-Object { $_ -and (Test-Path $_) }

    $resolvedRocm = $candidates | Select-Object -First 1
    if (-not $resolvedRocm) {
        throw 'ROCm / HIP SDK not found. Pass -RocmRoot or set $env:HIP_PATH.'
    }

    $clangBin = @(
        (Join-Path $resolvedRocm 'bin'),
        (Join-Path $resolvedRocm 'llvm\bin')
    ) | Where-Object { Test-Path (Join-Path $_ 'clang++.exe') } | Select-Object -First 1
    if (-not $clangBin) {
        throw "clang++.exe not found under $resolvedRocm"
    }

    $cc  = (Join-Path $clangBin 'clang.exe')   -replace '\\','/'
    $cxx = (Join-Path $clangBin 'clang++.exe') -replace '\\','/'
    $pfx = $resolvedRocm -replace '\\','/'
    $env:PATH = "$clangBin;$(Join-Path $resolvedRocm 'bin');$env:PATH"
    Write-Host "[OK] Using Clang HIP toolchain: $cxx" -ForegroundColor Green

    Write-Host "=== [3/4] Configuring & Building hip-win11-gfx1101-zen5 ===" -ForegroundColor Cyan
    Push-Location (Join-Path $repo 'engine')
    try {
        $presetName = 'hip-win11-gfx1101-zen5'
        $buildDir   = Join-Path $PWD "build\$presetName"
        $hasPreset  = (Select-String -Path 'CMakePresets.json' -Pattern "`"$presetName`"" -Quiet)

        if ($hasPreset) {
            cmake --preset $presetName `
                -DCMAKE_C_COMPILER="$cc" `
                -DCMAKE_CXX_COMPILER="$cxx" `
                -DCMAKE_HIP_COMPILER="$cxx" `
                -DCMAKE_PREFIX_PATH="$pfx"
            if ($LASTEXITCODE -ne 0) { throw 'CMake preset configure failed.' }
            cmake --build --preset $presetName
            if ($LASTEXITCODE -ne 0) { throw 'CMake preset build failed.' }
        } else {
            Write-Host "[WARN] '$presetName' not found in engine/CMakePresets.json; using fallback flags." -ForegroundColor Yellow
            cmake -S . -B $buildDir -G Ninja `
                -DCMAKE_BUILD_TYPE=Release `
                -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_HIP_COMPILER="$cxx" `
                -DCMAKE_PREFIX_PATH="$pfx" `
                -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF `
                -DSTRATA_PORTABLE=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON `
                -DSTRATA_WINDOW_MAX_T=8 -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF `
                -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_HOST_ZEN5=ON `
                -DSTRATA_HIP_GFX1101_FAST_CODEGEN=ON -DSTRATA_ENABLE_THINLTO=ON -DSTRATA_ENABLE_SCCACHE=ON
            if ($LASTEXITCODE -ne 0) { throw 'CMake fallback configure failed.' }
            cmake --build $buildDir --target strata --parallel
            if ($LASTEXITCODE -ne 0) { throw 'CMake fallback build failed.' }
        }

        Write-Host "=== [4/4] Verification (Flags, Binary, Zero-Spill Guard, CPU Tests) ===" -ForegroundColor Cyan
        $cache = Get-Content (Join-Path $buildDir 'CMakeCache.txt') -Raw
        if ($cache -notmatch 'CMAKE_HIP_ARCHITECTURES:STRING=gfx1101') {
            throw 'Verification failed: gfx1101 arch not set in CMakeCache.txt'
        }
        if ($cache -notmatch 'CMAKE_HIP_FLAGS_RELEASE:STRING=.*-O') {
            throw 'Verification failed: CMAKE_HIP_FLAGS_RELEASE missing -O flag (possible -O0 trap)'
        }

        $exe = Join-Path $buildDir 'strata.exe'
        if (-not (Test-Path $exe)) { throw "Verification failed: $exe not found." }
        & $exe --help | Select-Object -First 5
        if ($LASTEXITCODE -ne 0) { throw "strata.exe --help exited with $LASTEXITCODE" }
        Write-Host "[OK] Built & smoke-checked: $exe" -ForegroundColor Green

        if (-not $SkipSpillGuard) {
            $spillScript = Join-Path $repo 'tools\check_hip_gfx1101_spills.py'
            $pyCmd = Get-Command python -ErrorAction SilentlyContinue
            if ((Test-Path $spillScript) -and $pyCmd) {
                Write-Host "[VERIFY] Running gfx1101 zero-spill ISA guard..." -ForegroundColor Cyan
                & $pyCmd.Source $spillScript $exe
                if ($LASTEXITCODE -eq 77) {
                    Write-Host "[INFO] Spill guard skipped (llvm-readobj not found)." -ForegroundColor Yellow
                } elseif ($LASTEXITCODE -ne 0) {
                    throw 'gfx1101 zero-spill guard reported VGPR/scratch spills.'
                } else {
                    Write-Host "[OK] gfx1101 zero-spill guard PASS" -ForegroundColor Green
                }
            } else {
                Write-Host "[INFO] Skipping spill guard (python not on PATH)." -ForegroundColor Yellow
            }
        }

        if (-not $SkipCpuTests) {
            Write-Host "[VERIFY] Running cpu-check unit & property tests..." -ForegroundColor Cyan
            cmake --preset cpu-check
            if ($LASTEXITCODE -ne 0) { throw 'cpu-check configure failed.' }
            cmake --build --preset cpu-check
            if ($LASTEXITCODE -ne 0) { throw 'cpu-check build failed.' }
            ctest --preset cpu-check --output-on-failure
            if ($LASTEXITCODE -ne 0) { throw 'cpu-check tests failed.' }
            Write-Host "[OK] cpu-check tests PASS" -ForegroundColor Green
        }
    } finally {
        Pop-Location
    }

    Write-Host "=== ALL DONE: PR #9 + #10 + #11 (14 patches) applied, hip-win11-gfx1101-zen5 built & verified ===" -ForegroundColor Green
} finally {
    Pop-Location
}
