<#
.SYNOPSIS
  Windows 11 + ROCm 10.2 RX 7800 XT (14,848 MiB WDDM safe cap) MiniCPM5-15B-A2.5B + DSpark launcher.
#>
param(
    [ValidateSet("q5_k_m","q5_k_s","q6_k_s","q6_k","q4_k_m","q8_0")]
    [string]$Quant = "q5_k_m",
    [int]$Ctx = 131072,
    [ValidateSet("f16","q8_0","k8v4","q4_0")]
    [string]$Kv = "k8v4",
    [switch]$NoDspark,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Prof = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"
$PyArgs = @($Prof, "--platform", "win11", "--quant", $Quant, "--ctx", "$Ctx", "--kv", $Kv)
if ($NoDspark) { $PyArgs += "--no-dspark" }

$Plan = (python @PyArgs | Out-String) | ConvertFrom-Json
Write-Host "[MiniCPM5 Win11] $($Plan.filename) | Ctx: $($Plan.ctx_tokens) | KV: $($Plan.kv_fmt) | Mode: $($Plan.mode)"
Write-Host "[MiniCPM5 Win11] VRAM: $($Plan.vram_used_gib) / $($Plan.safe_vram_cap_gib) GiB | RAM: $($Plan.ram_used_gib) GiB | 0-SSD: $($Plan.zero_ssd_ok)"
if (-not $Plan.zero_ssd_ok) { throw "Strict 0-SSD invariant violated." }
if ($DryRun) { Write-Host "[DRY-RUN] $($Plan.launch_ps1)"; exit 0 }
Invoke-Expression $Plan.launch_ps1
