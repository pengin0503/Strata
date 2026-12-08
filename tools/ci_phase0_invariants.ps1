<#
.SYNOPSIS
    Day-1 Automated Windows 11 Phase 0 & Round 25 Invariant CI Runner for RX 7800 XT (gfx1101) + Ryzen 7 9700X (Zen 5).
.DESCRIPTION
    Executes mandatory Phase 0, Round 24, and Round 25 invariant gates:
      1. Environment hygiene (GPU_MAX_HW_QUEUES, STRATA_RDNA23_NO_PLE_MMAP, and STRATA_RDNA23_SPEC unset;
         STRATA_HC_Q8=0, STRATA_HIP_GRAPH=0, STRATA_HIP_VMM=0,
         STRATA_VERIFY_ASYNC_LAUNCH=0, PAL_DISABLE_SDMA=1, STRATA_NO_QWEN4_MEMORY_GUARD=1)
      2. Round 25 Track 7 build flag invariants (CXX-only -march=znver5, STRATA_PORTABLE=OFF,
         STRATA_BUILD_TESTS=OFF, gfx1101; forbids -mwavefrontsize64, global -ffast-math,
         -amdgpu-early-inline-all=true, global amdgpu-waves-per-eu, gfx11-generic)
      3. Round 25 runtime launcher invariants (STRATA_RDNA23_SPEC unset across scripts,
         --conversation-spill-mib 0, --mtp-vocab 0)
      4. Python unittest suite (`python -m unittest tests/test_*.py -v`)
      5. Node.js test suite (`node --test tests/*.test.mjs`)
      6. Hardware/OS safety preflight (`tools/strata_guard.py preflight`)
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$PythonExe = "python",
    [string]$NodeExe = "node",
    [switch]$AutoEnforceEnv,
    [switch]$SkipPreflight
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

$overallPass = $true

function Report-Gate([string]$Gate, [string]$Status, [string]$Detail) {
    $color = if ($Status -eq "PASS") { "Green" } elseif ($Status -eq "SKIP") { "Yellow" } else { "Red" }
    Write-Host ("[{0}] {1}: {2}" -f $Status, $Gate, $Detail) -ForegroundColor $color
    if ($Status -eq "FAIL") { $script:overallPass = $false }
}

# Gate 1: Environment hygiene (Phase 0 + Round 24 + Round 25 P0 invariants)
$envErrors = [System.Collections.Generic.List[string]]::new()
foreach ($unsetKey in @("GPU_MAX_HW_QUEUES", "STRATA_RDNA23_NO_PLE_MMAP", "STRATA_RDNA23_SPEC")) {
    $curVal = [Environment]::GetEnvironmentVariable($unsetKey, "Process")
    if (-not [string]::IsNullOrEmpty($curVal)) {
        if ($AutoEnforceEnv) { [Environment]::SetEnvironmentVariable($unsetKey, $null, "Process") }
        else { $envErrors.Add("$unsetKey='$curVal' must be UNSET") }
    }
}
$requiredEnv = [ordered]@{
    "STRATA_HC_Q8"                 = "0"
    "STRATA_HIP_GRAPH"             = "0"
    "STRATA_HIP_VMM"               = "0"
    "STRATA_VERIFY_ASYNC_LAUNCH"   = "0"
    "PAL_DISABLE_SDMA"             = "1"
    "STRATA_NO_QWEN4_MEMORY_GUARD" = "1"
}
foreach ($k in $requiredEnv.Keys) {
    $expected = $requiredEnv[$k]
    $actual = [Environment]::GetEnvironmentVariable($k, "Process")
    if ($actual -ne $expected) {
        if ($AutoEnforceEnv) { [Environment]::SetEnvironmentVariable($k, $expected, "Process") }
        else { $envErrors.Add("$k must be '$expected'") }
    }
}
if ($envErrors.Count -eq 0) {
    Report-Gate "EnvHygiene" "PASS" "GPU_MAX_HW_QUEUES/NO_PLE_MMAP/RDNA23_SPEC=<UNSET>, HC_Q8/HIP_GRAPH/HIP_VMM/VERIFY_ASYNC=0, PAL_DISABLE_SDMA/NO_QWEN4_MEMORY_GUARD=1"
} else {
    Report-Gate "EnvHygiene" "FAIL" ($envErrors -join "; ")
}

# Gate 2: Round 25 Track 7 Build Invariants (Zen 5 CXX-only + RX 7800 XT gfx1101)
$buildErrors = [System.Collections.Generic.List[string]]::new()
$forbiddenBuildFlags = @(
    "-mwavefrontsize64",
    "-ffast-math",
    "-amdgpu-early-inline-all=true",
    "amdgpu-waves-per-eu",
    "gfx11-generic"
)
$flagEnvVars = @(
    "CFLAGS",
    "CXXFLAGS",
    "HIPFLAGS",
    "CMAKE_C_FLAGS",
    "CMAKE_CXX_FLAGS",
    "CMAKE_HIP_FLAGS",
    "CMAKE_HIP_ARCHITECTURES",
    "AMDGPU_TARGETS",
    "GPU_TARGETS"
)

foreach ($varName in $flagEnvVars) {
    $val = [Environment]::GetEnvironmentVariable($varName, "Process")
    if ([string]::IsNullOrWhiteSpace($val)) { continue }
    foreach ($bad in $forbiddenBuildFlags) {
        if ($val -match [regex]::Escape($bad)) {
            $buildErrors.Add("Process env $varName contains forbidden flag '$bad'")
        }
    }
}
foreach ($hipVar in @("HIPFLAGS", "CMAKE_HIP_FLAGS")) {
    $val = [Environment]::GetEnvironmentVariable($hipVar, "Process")
    if (-not [string]::IsNullOrWhiteSpace($val) -and $val -match "(?i)-march=") {
        $buildErrors.Add("Process env $hipVar must not contain host -march= flag (CXX-only -march=znver5)")
    }
}

$buildBatPath = Join-Path $RepoRoot "tools\BUILD-CUSTOM-APP.bat"
if (-not (Test-Path -LiteralPath $buildBatPath)) {
    $buildErrors.Add("Missing tools\BUILD-CUSTOM-APP.bat")
} else {
    $buildBatRaw = Get-Content -LiteralPath $buildBatPath -Raw -Encoding UTF8
    if ($buildBatRaw -notmatch "(?m)STRATA_CMAKE_CXX_FLAGS=-march=znver5" -and $buildBatRaw -notmatch "(?m)-DCMAKE_CXX_FLAGS=.*-march=znver5") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must enforce CXX-only -march=znver5")
    }
    if ($buildBatRaw -notmatch "(?m)-DSTRATA_PORTABLE=OFF") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must enforce -DSTRATA_PORTABLE=OFF")
    }
    if ($buildBatRaw -notmatch "(?m)-DSTRATA_BUILD_TESTS=OFF") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must enforce -DSTRATA_BUILD_TESTS=OFF")
    }
    if ($buildBatRaw -notmatch "(?m)-DCMAKE_HIP_ARCHITECTURES=gfx1101") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must target -DCMAKE_HIP_ARCHITECTURES=gfx1101")
    }
    foreach ($line in ($buildBatRaw -split "`r?`n")) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed -match "^(?i)(REM\b|::)" -or $trimmed -match "(?i)findstr\b|FORBIDDEN|check_forbidden") {
            continue
        }
        foreach ($bad in $forbiddenBuildFlags) {
            if ($trimmed -match [regex]::Escape($bad)) {
                $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat active line contains forbidden flag '$bad': $trimmed")
            }
        }
        if ($trimmed -match "(?i)(CMAKE_HIP_FLAGS|HIPFLAGS)" -and $trimmed -match "(?i)-march=") {
            $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must not pass -march= to HIP flags: $trimmed")
        }
    }
}

$engineCmakePath = Join-Path $RepoRoot "engine\CMakeLists.txt"
if (Test-Path -LiteralPath $engineCmakePath) {
    $cmakeLines = Get-Content -LiteralPath $engineCmakePath -Encoding UTF8
    foreach ($line in $cmakeLines) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        foreach ($bad in $forbiddenBuildFlags) {
            if ($trimmed -match [regex]::Escape($bad)) {
                $buildErrors.Add("engine\CMakeLists.txt contains forbidden flag '$bad': $trimmed")
            }
        }
    }
}

if ($buildErrors.Count -eq 0) {
    Report-Gate "BuildFlagsInvariants" "PASS" "CXX-only -march=znver5, STRATA_PORTABLE=OFF, STRATA_BUILD_TESTS=OFF, gfx1101; 0 forbidden flags"
} else {
    Report-Gate "BuildFlagsInvariants" "FAIL" ($buildErrors -join "; ")
}

# Gate 3: Round 25 Runtime Launcher Invariants (STRATA_RDNA23_SPEC unset, --conversation-spill-mib 0, --mtp-vocab 0)
$r25Errors = [System.Collections.Generic.List[string]]::new()

$specUnsetTargets = @(
    @{ Path = "tools\BUILD-CUSTOM-APP.bat"; Pattern = "(?m)^\s*set\s+STRATA_RDNA23_SPEC=\s*$" },
    @{ Path = "tools\SYNC-UPSTREAM-RX7800XT.ps1"; Pattern = "Remove-Item\s+Env:STRATA_RDNA23_SPEC\b" },
    @{ Path = "tools\strata_launch_rx7800xt.ps1"; Pattern = "Remove-Item\s+Env:STRATA_RDNA23_SPEC\b" },
    @{ Path = "tools\strata_launch_qwen4_balanced.ps1"; Pattern = "Remove-Item\s+Env:STRATA_RDNA23_SPEC\b" }
)
foreach ($t in $specUnsetTargets) {
    $full = Join-Path $RepoRoot $t.Path
    if (Test-Path -LiteralPath $full) {
        $raw = Get-Content -LiteralPath $full -Raw -Encoding UTF8
        if ($raw -notmatch $t.Pattern) {
            $r25Errors.Add("$($t.Path) must explicitly unset STRATA_RDNA23_SPEC")
        }
    }
}

$rxLaunchPath = Join-Path $RepoRoot "tools\strata_launch_rx7800xt.ps1"
if (Test-Path -LiteralPath $rxLaunchPath) {
    $rxRaw = Get-Content -LiteralPath $rxLaunchPath -Raw -Encoding UTF8
    if ($rxRaw -notmatch '"--conversation-spill-mib"\s*,\s*"0"' -and $rxRaw -notmatch '--conversation-spill-mib\s+0\b') {
        $r25Errors.Add("tools\strata_launch_rx7800xt.ps1 must enforce '--conversation-spill-mib 0'")
    }
}

$q4BalancedPath = Join-Path $RepoRoot "tools\strata_launch_qwen4_balanced.ps1"
if (Test-Path -LiteralPath $q4BalancedPath) {
    $q4Raw = Get-Content -LiteralPath $q4BalancedPath -Raw -Encoding UTF8
    if ($q4Raw -notmatch '"--mtp-vocab"\s*,\s*"0"' -and $q4Raw -notmatch '--mtp-vocab\s+0\b') {
        $r25Errors.Add("tools\strata_launch_qwen4_balanced.ps1 must enforce '--mtp-vocab 0'")
    }
}

if ($r25Errors.Count -eq 0) {
    Report-Gate "Round25RuntimeInvariants" "PASS" "STRATA_RDNA23_SPEC unset across scripts, --conversation-spill-mib 0, --mtp-vocab 0 verified"
} else {
    Report-Gate "Round25RuntimeInvariants" "FAIL" ($r25Errors -join "; ")
}

Push-Location $RepoRoot
try {
    # Gate 4: Python unittest
    $pyTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "test_*.py" -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    & $PythonExe -m unittest @pyTests -v
    if ($LASTEXITCODE -eq 0) { Report-Gate "PythonUnittest" "PASS" "tests/test_*.py passed" }
    else { Report-Gate "PythonUnittest" "FAIL" "python unittest rc=$LASTEXITCODE" }

    # Gate 5: Node tests
    $mjsTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "*.test.mjs" -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    if ($mjsTests.Count -gt 0) {
        & $NodeExe --test @mjsTests
        if ($LASTEXITCODE -eq 0) { Report-Gate "NodeTest" "PASS" "$($mjsTests.Count) suite(s) passed" }
        else { Report-Gate "NodeTest" "FAIL" "node --test rc=$LASTEXITCODE" }
    } else {
        Report-Gate "NodeTest" "SKIP" "No tests/*.test.mjs found"
    }

    # Gate 6: strata_guard preflight
    if ($SkipPreflight) {
        Report-Gate "StrataGuardPreflight" "SKIP" "Skipped via -SkipPreflight"
    } else {
        & $PythonExe (Join-Path $RepoRoot "tools\strata_guard.py") preflight
        if ($LASTEXITCODE -eq 0) { Report-Gate "StrataGuardPreflight" "PASS" "preflight passed" }
        else { Report-Gate "StrataGuardPreflight" "FAIL" "strata_guard preflight rc=$LASTEXITCODE" }
    }
} finally {
    Pop-Location
}

if (-not $overallPass) { exit 1 }
exit 0
