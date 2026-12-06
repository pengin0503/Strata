# One-command Windows installer for alesha-v3 verify/session/generate wiring + Wave A gfx1101 critical bugfixes.
# Usage: powershell -ExecutionPolicy Bypass -File .\tools\APPLY-ALESHA-V3-WIRING.ps1
$ErrorActionPreference = "Stop"

$patches = @(
    "patches/alesha_v3_verify_and_generate.patch",
    "patches/wave_a_gfx1101_critical_fixes.patch"
)

foreach ($p in $patches) {
    if (-not (Test-Path $p)) {
        Write-Warning "Patch not found (skipping): $p"
        continue
    }
    git apply --check --reverse $p 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] Already applied: $p" -ForegroundColor Green
        continue
    }
    git apply --check $p
    if ($LASTEXITCODE -ne 0) {
        throw "git apply --check failed for $p"
    }
    git apply $p
    Write-Host "[APPLIED] $p" -ForegroundColor Cyan
}

Write-Host "All patches applied cleanly. Rebuild with: cmake --build build --config Release --target strata-generate" -ForegroundColor Green
