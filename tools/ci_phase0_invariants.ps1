<#
.SYNOPSIS
    Day-1 Automated Windows 11 Phase 0 Invariant CI Runner for RX 7800 XT (gfx1101).
.DESCRIPTION
    Executes mandatory Phase 0 invariant gates:
      1. Environment hygiene (GPU_MAX_HW_QUEUES unset, STRATA_HC_Q8=0 #8345, STRATA_HIP_GRAPH=0)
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

$envErrors = [System.Collections.Generic.List[string]]::new()
if (-not [string]::IsNullOrEmpty($env:GPU_MAX_HW_QUEUES)) {
    if ($AutoEnforceEnv) { Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue }
    else { $envErrors.Add("GPU_MAX_HW_QUEUES='$($env:GPU_MAX_HW_QUEUES)' must be UNSET") }
}
if ($env:STRATA_HC_Q8 -ne "0") {
    if ($AutoEnforceEnv) { $env:STRATA_HC_Q8 = "0" }
    else { $envErrors.Add("STRATA_HC_Q8 must be '0' (#8345)") }
}
if ($env:STRATA_HIP_GRAPH -ne "0") {
    if ($AutoEnforceEnv) { $env:STRATA_HIP_GRAPH = "0" }
    else { $envErrors.Add("STRATA_HIP_GRAPH must be '0'") }
}
if ($envErrors.Count -eq 0) { Report-Gate "EnvHygiene" "PASS" "GPU_MAX_HW_QUEUES=<UNSET>, STRATA_HC_Q8=0, STRATA_HIP_GRAPH=0" }
else { Report-Gate "EnvHygiene" "FAIL" ($envErrors -join "; ") }

Push-Location $RepoRoot
try {
    & $PythonExe -m unittest discover -s tests -p "test_*.py" -v
    if ($LASTEXITCODE -eq 0) { Report-Gate "PythonUnittest" "PASS" "tests/test_*.py passed" }
    else { Report-Gate "PythonUnittest" "FAIL" "python unittest rc=$LASTEXITCODE" }

    $mjsTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "*.test.mjs" -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    if ($mjsTests.Count -gt 0) {
        & $NodeExe --test @mjsTests
        if ($LASTEXITCODE -eq 0) { Report-Gate "NodeTest" "PASS" "$($mjsTests.Count) suite(s) passed" }
        else { Report-Gate "NodeTest" "FAIL" "node --test rc=$LASTEXITCODE" }
    } else {
        Report-Gate "NodeTest" "SKIP" "No tests/*.test.mjs found"
    }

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
