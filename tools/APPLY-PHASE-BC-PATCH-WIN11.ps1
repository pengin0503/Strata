#Requires -Version 5.1
<#
.SYNOPSIS
    Applies the RX 7800 XT Breakthrough Phase B/C + Phase D (Format-Agnostic) source patches cleanly on Windows 11.
    Run this once after checking out `feat/rx7800xt-breakthrough-phase-abc` before building `strata.exe` / `strata-q4-lite.exe`.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$patchFiles = @(
    (Join-Path $RepoRoot 'patches\rx7800xt_breakthrough_phase_bc_large_files.patch'),
    (Join-Path $RepoRoot 'patches\rx7800xt_breakthrough_phase_d_format_agnostic.patch')
)

foreach ($pf in $patchFiles) {
    if (-not (Test-Path $pf)) { throw "Patch file not found: $pf" }
}

Push-Location $RepoRoot
try {
    foreach ($pf in $patchFiles) {
        Write-Host "Applying patch: $pf" -ForegroundColor Cyan
        if ($CheckOnly) {
            & git apply --check --ignore-whitespace $pf
            if ($LASTEXITCODE -ne 0) { throw "git apply --check failed on $pf" }
        } else {
            & git apply --ignore-whitespace $pf
            if ($LASTEXITCODE -ne 0) { throw "git apply failed on $pf (exit $LASTEXITCODE)" }
        }
    }
    Write-Host "[OK] Phase B/C + Phase D (Format-Agnostic) patches complete." -ForegroundColor Green
    Write-Host "Next steps:" -ForegroundColor Yellow
    Write-Host "  1. Phase A (no rebuild needed):     .\tools\BENCH-PHASE-A-RX7800XT-WIN11.ps1"
    Write-Host "  2. Rebuild strata.exe & q4-lite.exe + ctest -R rx7800xt_breakthrough_phase_bc_test"
    Write-Host "  3. Phase B/C 1-var A/B:             .\tools\BENCH-PHASE-BC-RX7800XT-WIN11.ps1 -PrefillTiming"
    Write-Host "  4. Phase D Dual-Engine 1-var A/B:   .\tools\BENCH-PHASE-D-FORMAT-AGNOSTIC-WIN11.ps1"
} finally {
    Pop-Location
}
