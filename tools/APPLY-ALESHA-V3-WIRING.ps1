param(
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
$patch = Join-Path $PSScriptRoot "..\patches\alesha_v3_verify_and_generate.patch"
if (!(Test-Path $patch)) { throw "Patch not found: $patch" }

if ($CheckOnly) {
    git apply --check $patch
    Write-Host "[OK] alesha_v3_verify_and_generate.patch applies cleanly."
    exit 0
}

# Idempotent apply: check if already applied via --reverse --check
$rev = & git apply --reverse --check $patch 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "[SKIP] alesha_v3_verify_and_generate.patch is already applied."
    exit 0
}

git apply $patch
Write-Host "[APPLIED] alesha_v3_verify_and_generate.patch applied cleanly (verify.cpp, generate.cpp, prefill.cpp, verify_kernels.cu, ngram.cpp, server.py)."
