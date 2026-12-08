<#
.SYNOPSIS
    Day-1 Automated Windows 11 Phase 0 Invariant CI Runner for RX 7800 XT (gfx1101).
.DESCRIPTION
    Executes mandatory Phase 0 & Round 24 invariant gates:
      1. Environment hygiene (GPU_MAX_HW_QUEUES & STRATA_RDNA23_NO_PLE_MMAP unset;
         STRATA_HC_Q8=0, STRATA_HIP_GRAPH=0, STRATA_HIP_VMM=0,
         STRATA_VERIFY_ASYNC_LAUNCH=0, PAL_DISABLE_SDMA=1, STRATA_NO_QWEN4_MEMORY_GUARD=1)
      2. Python unittest suite (`python -m unittest discover -s tests -p "test_*.py" -v`)
      3. Node.js test suite (`node --test tests/*.test.mjs`)
      4. Hardware/OS safety preflight (`tools/strata_guard.py preflight`)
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

# Gate 1: Environment hygiene (Phase 0 + Round 24 P0 invariants)
$envErrors = [System.Collections.Generic.List[string]]::new()
foreach ($unsetKey in @("GPU_MAX_HW_QUEUES", "STRATA_RDNA23_NO_PLE_MMAP")) {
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
    Report-Gate "EnvHygiene" "PASS" "GPU_MAX_HW_QUEUES/NO_PLE_MMAP=<UNSET>, HC_Q8/HIP_GRAPH/HIP_VMM/VERIFY_ASYNC=0, PAL_DISABLE_SDMA/NO_QWEN4_MEMORY_GUARD=1"
} else {
    Report-Gate "EnvHygiene" "FAIL" ($envErrors -join "; ")
}

Push-Location $RepoRoot
try {
    # Gate 2: Python unittest
    & $PythonExe -m unittest discover -s tests -p "test_*.py" -v
    if ($LASTEXITCODE -eq 0) { Report-Gate "PythonUnittest" "PASS" "tests/test_*.py passed" }
    else { Report-Gate "PythonUnittest" "FAIL" "python unittest rc=$LASTEXITCODE" }

    # Gate 3: Node tests
    $mjsTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "*.test.mjs" -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    if ($mjsTests.Count -gt 0) {
        & $NodeExe --test @mjsTests
        if ($LASTEXITCODE -eq 0) { Report-Gate "NodeTest" "PASS" "$($mjsTests.Count) suite(s) passed" }
        else { Report-Gate "NodeTest" "FAIL" "node --test rc=$LASTEXITCODE" }
    } else {
        Report-Gate "NodeTest" "SKIP" "No tests/*.test.mjs found"
    }

    # Gate 4: strata_guard preflight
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
