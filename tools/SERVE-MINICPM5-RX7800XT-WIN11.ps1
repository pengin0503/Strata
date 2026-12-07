<#
.SYNOPSIS
  Windows 11 + ROCm 10.2 RX 7800 XT (14,848 MiB WDDM safe cap) MiniCPM5-15B-A2.5B + DSpark launcher.
  Supports 256K-512K primary targets with OctaveKV (octave3) and 10 GGUF quantizations (strict 0-SSD).
#>
param(
    [ValidateSet("q5_k_m","q4_k_m","iq4_nl","q4_k_s","iq4_xs","q4_k_l","q5_k_s","q6_k_s","q6_k","q8_0")]
    [string]$Quant = "q5_k_m",
    [ValidateSet(131072,262144,524288)]
    [int]$Ctx = 262144,
    [ValidateSet("octave3","q4_0","k8v4","q8_0","f16")]
    [string]$Kv = "octave3",
    [switch]$NoDspark,
    [switch]$EnableQwen4Ports,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Prof = Join-Path $RepoRoot "tools\strata_minicpm5_profile.py"
$PyArgs = @($Prof, "--platform", "win11", "--quant", $Quant, "--ctx", "$Ctx", "--kv", $Kv)
if ($NoDspark) { $PyArgs += "--no-dspark" }

$Plan = (python @PyArgs | Out-String) | ConvertFrom-Json
$Res = $Plan.expert_residency
Write-Host "[MiniCPM5 Win11] $($Plan.filename) | Ctx: $($Plan.ctx_tokens) | KV: $($Plan.kv_fmt) | Mode: $($Plan.mode)"
Write-Host "[MiniCPM5 Win11] VRAM: $($Plan.vram_used_gib) / $($Plan.safe_vram_cap_gib) GiB | RAM: $($Plan.ram_used_gib) GiB | Experts VRAM/RAM: $($Res.hot_experts_vram)/$($Res.cold_experts_ram) | 0-SSD: $($Plan.zero_ssd_ok)"
if (-not $Plan.zero_ssd_ok) { throw "Strict 0-SSD invariant violated." }

$LaunchCmd = $Plan.launch_ps1
if ($EnableQwen4Ports) {
    $PortFlags = @(
        '$env:STRATA_MINICPM5_OCTAVE_KV="1"',
        '$env:STRATA_MINICPM5_HOTSET_REBALANCE="1"',
        '$env:STRATA_MINICPM5_ZEN5_COLD_EXPERT="1"',
        '$env:STRATA_MINICPM5_TRUSTKL_TOPK="1"',
        '$env:STRATA_MINICPM5_MONOMOE="1"',
        '$env:STRATA_MINICPM5_OS_TUNE="1"'
    ) -join "; "
    $LaunchCmd = "$PortFlags; $LaunchCmd"
}

if ($DryRun) { Write-Host "[DRY-RUN] $LaunchCmd"; exit 0 }
Invoke-Expression $LaunchCmd
