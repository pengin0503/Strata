#Requires -Version 5.1
<#
.SYNOPSIS
    Head-to-head RX 7800 XT (gfx1101) A/B sweep for `strata-q4-lite.exe` (.strata Compact/Balanced)
    with PR #13 upstream optimizations (#8236/#8237/#8282/#8284/#8285).
#>
[CmdletBinding()]
param(
    [string]$Q4LiteExe = 'K:\Strata\build-q4lite-gfx1101\strata-q4-lite.exe',
    [string]$ModelStrata = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-Balanced.strata',
    [string]$PleGguf = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-PLE-Q4.gguf',
    [string]$MtpStrata = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-MTP.strata',
    [string]$DraftVocab = '',
    [int]$MaxCtx = 32768,
    [int]$MaxTokens = 256,
    [int]$Spec = 3,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Enforce RX 7800 XT invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

$arms = @(
    @{ Name = 'q4lite_base';          Env = @{};                                                            Extra = @() },
    @{ Name = 'q4lite_moe_tc20';      Env = @{ STRATA_Q4_MOE_TC_MODE = '20' };                              Extra = @() },
    @{ Name = 'q4lite_hc_upmix';      Env = @{ STRATA_Q4_HC_UPMIX = '1' };                                  Extra = @() },
    @{ Name = 'q4lite_hip_combo';     Env = @{ STRATA_Q4_MOE_TC_MODE = '20'; STRATA_Q4_HC_UPMIX = '1' };    Extra = @() },
    @{ Name = 'q4lite_no_bf16_ref';   Env = @{ STRATA_Q4_NO_BF16_ROUTER = '1' };                            Extra = @() }
)
if ($DraftVocab -and (Test-Path $DraftVocab)) {
    $arms += @{ Name = 'q4lite_draft_vocab'; Env = @{ STRATA_Q4_MOE_TC_MODE = '20'; STRATA_Q4_HC_UPMIX = '1' }; Extra = @('--draft-vocab', $DraftVocab) }
}

$outDir = Join-Path $PSScriptRoot '..\bench-results\pr13_q4lite_vs_gguf'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

foreach ($arm in $arms) {
    $argsList = @(
        '--model', $ModelStrata,
        '--ple-gguf', $PleGguf,
        '--mtp', $MtpStrata,
        '--spec', "$Spec",
        '--max-ctx', "$MaxCtx",
        '--kv-init-cells', '8192',
        '--vram-reserve', '1024',
        '--temp', '0',
        '--seed', '42',
        '--gen', "$MaxTokens"
    ) + $arm.Extra

    Write-Host "`n=== Arm: $($arm.Name) ===" -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "  ENV: $($arm.Env | ConvertTo-Json -Compress)"
        Write-Host "  CMD: $Q4LiteExe $($argsList -join ' ')"
        continue
    }

    if (-not (Test-Path $Q4LiteExe)) { throw "Missing $Q4LiteExe. Run .\tools\IMPORT-AND-BUILD-Q4LITE-WIN11.ps1 first." }
    foreach ($k in @('STRATA_Q4_MOE_TC_MODE', 'STRATA_Q4_HC_UPMIX', 'STRATA_Q4_NO_BF16_ROUTER', 'STRATA_Q4_NO_ELASTIC_MTP')) {
        Remove-Item "Env:$k" -ErrorAction SilentlyContinue
    }
    foreach ($kv in $arm.Env.GetEnumerator()) {
        Set-Item "Env:$($kv.Key)" $kv.Value
    }

    $logPath = Join-Path $outDir "$($arm.Name).log"
    & $Q4LiteExe @argsList 2>&1 | Tee-Object -FilePath $logPath
}
