<#
.SYNOPSIS
    Applies PR #14 (Qwen4-35B-A3B 1M Context, PLE 2-bit CP2 0-SSD, SAM Cascade, GDN Decay Scaling)
    on top of a PR #12-applied Strata tree on Windows 11 (RX 7800 XT gfx1101, 32 GB DDR5).
.DESCRIPTION
    Applies the 3 PR #14 patches sequentially with --check first, verifies ink_* is untouched,
    and ensures GPU_MAX_HW_QUEUES is unset. All new features are opt-in (default OFF).
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Guardrail: GPU_MAX_HW_QUEUES must NEVER be set on RX 7800 XT gfx1101
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue

$patches = @(
    "patches/pr14_pkg_a_rope_1m_and_sam.patch",
    "patches/pr14_pkg_b_ple_cp2_reader.patch",
    "patches/pr14_pkg_d_gdn_decay_scale.patch"
)

Push-Location $RepoRoot
try {
    foreach ($p in $patches) {
        if (-not (Test-Path $p)) {
            throw "Missing patch: $p"
        }
        Write-Host "[PR14] Checking $p ..."
        git apply --check $p
        if ($LASTEXITCODE -ne 0) {
            throw "git apply --check failed for $p"
        }
        if (-not $CheckOnly) {
            Write-Host "[PR14] Applying $p ..."
            git apply $p
            if ($LASTEXITCODE -ne 0) {
                throw "git apply failed for $p"
            }
        }
    }

    $inkTouched = git diff --name-only | Where-Object { $_ -match "ink_" }
    if ($inkTouched) {
        throw "Safety violation: ink_* files modified: $($inkTouched -join ', ')"
    }

    if ($CheckOnly) {
        Write-Host "[PR14] All 3 patches passed dry-run (--check). No files modified." -ForegroundColor Green
    } else {
        Write-Host "[PR14] All 3 patches applied cleanly (ink_* untouched). Next: rebuild strata.exe and run tools/LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -DryRun" -ForegroundColor Green
    }
} finally {
    Pop-Location
}
