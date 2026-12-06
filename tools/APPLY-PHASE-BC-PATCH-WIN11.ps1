#Requires -Version 5.1
<#
.SYNOPSIS
    Applies the RX 7800 XT Breakthrough Phase B/C/D/E/F engine patches on Windows 11.
.DESCRIPTION
    Applies patches/rx7800xt_breakthrough_phase_bcde_consolidated.patch followed by
    patches/rx7800xt_breakthrough_phase_f_delta.patch cleanly onto the checked-out
    PR #20 branch (feat/rx7800xt-breakthrough-phase-abc). All optimizations are opt-in
    (default OFF, Delta-KLD = 0.0 when disabled).
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$Reverse
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Patches = @(
    (Join-Path $RepoRoot "patches\rx7800xt_breakthrough_phase_bcde_consolidated.patch"),
    (Join-Path $RepoRoot "patches\rx7800xt_breakthrough_phase_f_delta.patch")
)
if ($Reverse) { [array]::Reverse($Patches) }

foreach ($p in $Patches) {
    if (-not (Test-Path $p)) { throw "Patch file not found: $p" }
}

Push-Location $RepoRoot
try {
    foreach ($p in $Patches) {
        $gitArgs = @("apply", "--whitespace=nowarn")
        if ($Reverse)   { $gitArgs += "-R" }
        if ($CheckOnly) { $gitArgs += "--check" }
        $gitArgs += $p

        Write-Host "[Strata RX7800XT] Running: git $($gitArgs -join ' ')" -ForegroundColor Cyan
        & git @gitArgs
        if ($LASTEXITCODE -ne 0) {
            throw "git apply failed on $p with exit code $LASTEXITCODE"
        }
    }

    if ($CheckOnly) {
        Write-Host "[Strata RX7800XT] Patch check PASSED (Phase B+C+D+E+F)." -ForegroundColor Green
    } elseif ($Reverse) {
        Write-Host "[Strata RX7800XT] Patches reverted cleanly." -ForegroundColor Yellow
    } else {
        Write-Host "[Strata RX7800XT] Phase B+C+D+E+F patches applied cleanly." -ForegroundColor Green
        Write-Host "Next: Rebuild with CMake/Ninja (ROCm 10.2 HIP) and run tools\BENCH-PHASE-EF-RX7800XT-WIN11.ps1" -ForegroundColor Gray
    }
} finally {
    Pop-Location
}
