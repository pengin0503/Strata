<#
.SYNOPSIS
  Windows 11 + ROCm 10.2 RX 7800 XT (14,848 MiB WDDM safe cap) Gemma 4 / Gemma-Next launcher.
  Delegates memory-budget planning directly to tools/strata_gemma4_profile.py --platform win11.
#>
param(
    [ValidateSet("26b-a4b","12b-unified","e4b","e2b","gemma5-preview")]
    [string]$Model = "26b-a4b",
    [ValidateSet("auto","q8_0","ud-q6-k-xl","ud-q8-k-xl","bf16","q4","q8")]
    [string]$Quant = "auto",
    [int]$Ctx = 0,
    [switch]$NoMtp,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ProfScript = Join-Path $RepoRoot "tools\strata_gemma4_profile.py"

$PyArgs = @($ProfScript, "--platform", "win11", "--model", $Model, "--quant", $Quant)
if ($Ctx -gt 0) { $PyArgs += @("--ctx", "$Ctx") }
if ($NoMtp) { $PyArgs += "--no-mtp" }

$PlanJson = python @PyArgs | Out-String
$Plan = $PlanJson | ConvertFrom-Json

Write-Host "[Gemma4 Win11] Model: $($Plan.model) | Quant: $($Plan.quant_label) | Ctx: $($Plan.ctx_tokens) | Mode: $($Plan.mode)"
Write-Host "[Gemma4 Win11] VRAM: $($Plan.vram_used_gib) / $($Plan.safe_hip_cap_gib) GiB | RAM: $($Plan.ram_used_gib) GiB | 0-SSD: $($Plan.zero_ssd_ok)"
if ($Plan.advisory) {
    Write-Warning $Plan.advisory
}
if (-not $Plan.zero_ssd_ok) {
    throw "Strict 0-SSD invariant violated for requested configuration."
}
if ($DryRun) {
    Write-Host "[DRY-RUN] $($Plan.launch_ps1)"
    exit 0
}
Invoke-Expression $Plan.launch_ps1
