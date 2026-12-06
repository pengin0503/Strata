#Requires -Version 5.1
<#
.SYNOPSIS
    Applies the RX 7800 XT Breakthrough Phase B/C/D/E consolidated engine patch on Windows 11.
.DESCRIPTION
    Applies patches/rx7800xt_breakthrough_phase_bcde_consolidated.patch cleanly onto the checked-out
    PR #20 branch (feat/rx7800xt-breakthrough-phase-abc). All optimizations are opt-in (default OFF,
    Delta-KLD = 0.0 when disabled) and preserve RX 7800 XT invariants (GPU_MAX_HW_QUEUES unset,
    STRATA_HIP_GRAPH=0, STRATA_HIP_SAFE_CAP_MIB<=14848, 0-SSD operation).
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$Reverse
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PatchFile = Join-Path $RepoRoot "patches\rx7800xt_breakthrough_phase_bcde_consolidated.patch"

if (-not (Test-Path $PatchFile)) {
    throw "Patch file not found: $PatchFile"
}

Push-Location $RepoRoot
try {
    $gitArgs = @("apply", "--whitespace=nowarn")
    if ($Reverse)   { $gitArgs += "-R" }
    if ($CheckOnly) { $gitArgs += "--check" }
    $gitArgs += $PatchFile

    Write-Host "[Strata RX7800XT] Running: git $($gitArgs -join ' ')" -ForegroundColor Cyan
    & git @gitArgs
    if ($LASTEXITCODE -ne 0) {
        throw "git apply failed with exit code $LASTEXITCODE"
    }

    if ($CheckOnly) {
        Write-Host "[Strata RX7800XT] Patch check PASSED (Phase B+C+D+E consolidated)." -ForegroundColor Green
    } elseif ($Reverse) {
        Write-Host "[Strata RX7800XT] Patch reverted cleanly." -ForegroundColor Yellow
    } else {
        Write-Host "[Strata RX7800XT] Phase B+C+D+E consolidated patch applied cleanly." -ForegroundColor Green
        Write-Host "Next: Rebuild with CMake/Ninja (ROCm 10.2 HIP) and run tools\BENCH-PHASE-D-FORMAT-AGNOSTIC-WIN11.ps1" -ForegroundColor Gray
    }
} finally {
    Pop-Location
}
