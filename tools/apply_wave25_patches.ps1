param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
Set-Location $RepoRoot

$patches = @(
    "patches\wave25_dflash2_qwen4_parity.patch",
    "patches\wave25_rdna3_wave32_and_kernels.patch",
    "patches\wave25_core_headers_and_tools.patch",
    "patches\wave25_pr8118_run_context.patch",
    "patches\wave25_settings_register.patch"
)

foreach ($p in $patches) {
    if (-not (Test-Path $p)) {
        throw "Patch not found: $p"
    }
    & git apply --reverse --check $p 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[SKIP] Already applied: $p"
        continue
    }
    if ($CheckOnly) {
        & git apply --check $p
        if ($LASTEXITCODE -ne 0) { throw "git apply --check failed: $p" }
        Write-Host "[CHECK OK] $p"
    } else {
        & git apply $p
        if ($LASTEXITCODE -ne 0) { throw "git apply failed: $p" }
        Write-Host "[APPLIED] $p"
    }
}

Write-Host "Wave 25 patches complete."
