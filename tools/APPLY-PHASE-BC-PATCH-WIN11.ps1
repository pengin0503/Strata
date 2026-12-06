#Requires -Version 5.1
<#
.SYNOPSIS
    Applies the RX 7800 XT Breakthrough Phase B/C large-file source patch cleanly on Windows 11.
    Run this once after checking out `feat/rx7800xt-breakthrough-phase-abc` before building `strata.exe`.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$patchFile = Join-Path $RepoRoot 'patches\rx7800xt_breakthrough_phase_bc_large_files.patch'
if (-not (Test-Path $patchFile)) {
    throw "Patch file not found: $patchFile"
}

Push-Location $RepoRoot
try {
    Write-Host "Checking patch cleanliness: $patchFile" -ForegroundColor Cyan
    & git apply --check --ignore-whitespace $patchFile
    if ($LASTEXITCODE -ne 0) {
        throw "git apply --check failed (patch may already be applied or branch diverged)."
    }
    if ($CheckOnly) {
        Write-Host "[OK] Patch applies cleanly (--CheckOnly)." -ForegroundColor Green
        return
    }
    & git apply --ignore-whitespace $patchFile
    if ($LASTEXITCODE -ne 0) {
        throw "git apply failed with exit code $LASTEXITCODE."
    }
    Write-Host "[OK] Phase B/C large-file patch applied cleanly." -ForegroundColor Green
    Write-Host "Next steps:" -ForegroundColor Yellow
    Write-Host "  1. Phase A (no rebuild needed): .\tools\BENCH-PHASE-A-RX7800XT-WIN11.ps1"
    Write-Host "  2. Rebuild build-gfx1101-verify\strata.exe + run ctest -R rx7800xt_breakthrough_phase_bc_test"
    Write-Host "  3. Phase B/C 1-var A/B:         .\tools\BENCH-PHASE-BC-RX7800XT-WIN11.ps1"
} finally {
    Pop-Location
}
