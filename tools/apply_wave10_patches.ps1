<#
.SYNOPSIS
    Applies or reverts all Wave 10 opt-in C++/HIP patches in patches/wave10_*.patch cleanly via git apply.
.EXAMPLE
    .\tools\apply_wave10_patches.ps1
    .\tools\apply_wave10_patches.ps1 -Revert
#>
[CmdletBinding()]
param(
    [switch]$Revert,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$patches = Get-ChildItem -Path ".\patches\wave10_*.patch" | Sort-Object Name
if ($patches.Count -eq 0) {
    Write-Host "No Wave 10 patch files found under .\patches\" -ForegroundColor Yellow
    exit 0
}

foreach ($p in $patches) {
    $argsList = @("apply")
    if ($Revert) { $argsList += "-R" }
    if ($CheckOnly) { $argsList += "--check" }
    $argsList += $p.FullName
    Write-Host ("git " + ($argsList -join " ")) -ForegroundColor Cyan
    & git @argsList
    if ($LASTEXITCODE -ne 0) {
        throw "Failed on patch: $($p.Name)"
    }
}
Write-Host "All $($patches.Count) Wave 10 patches processed successfully." -ForegroundColor Green
