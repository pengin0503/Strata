#Requires -Version 5.1
<#
.SYNOPSIS
    1-click Windows 11 A/B benchmark & greedy Top-1 parity verifier for PR #9 + PR #10 on RX 7800 XT + Ryzen 7 9700X.
.DESCRIPTION
    Runs 3 identical greedy (--temp 0) batch=1 single-stream passes against the same Qwen4-35B-A3B pack:
      (A) Baseline (all new PR #9 / PR #10 switches OFF)
      (B) PR #9 P0 Fixes ON
      (C) PR #9 + PR #10 (Waves 1-3) ON
    Compares exact generated text (Top-1 greedy parity), wall-clock latency, and reported tok/s,
    writing a timestamped CSV summary under bench-results/.
#>
[CmdletBinding()]
param(
    [string]$StrataExe  = ".\engine\build\hip-win11-gfx1101-zen5\strata.exe",
    [string]$PackPath   = "K:\Models\Qwen4-35B-A3B-Balanced\Qwen4-35B-A3B-Balanced.strata",
    [string]$PleGguf    = "K:\Models\Qwen4-35B-A3B-Balanced\Qwen4-35B-A3B-PLE-Q4.gguf",
    [string]$JaHeadGguf = "K:\Models\Qwen4-35B-A3B-Balanced\output-head-ja-q8_0.gguf",
    [int]$MaxTokens     = 128,
    [int]$PoolWorkers   = 6,
    [string]$Prompt     = "Explain the memory hierarchy of AMD RDNA3 (gfx1101) and how 64MB Infinity Cache helps LLM decode in 5 concise bullet points."
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path $StrataExe)) { throw "strata.exe not found: $StrataExe (run .\tools\APPLY-MEGA-OPT-WIN11.ps1 first)" }
if (-not (Test-Path $PackPath))  { throw "Pack not found: $PackPath" }

$allSwitches = @(
    'STRATA_GR_UP75', 'STRATA_PF_MOE_FUSED_DEQUANT', 'STRATA_WIN_SINGLE_GPU_PIN_BUDGET',
    'STRATA_GFX1101_KV_IC', 'STRATA_KV_Q8_DEDUP', 'STRATA_PLE_SIMD_FIX', 'STRATA_SSE_FAST',
    'STRATA_HIP_DEQUANT_WIDE', 'STRATA_ROPE_FAST_BUILD', 'STRATA_ROUTER_256_NATIVE',
    'STRATA_HIP_FAST_EVENTS', 'STRATA_DF2_FAST_PATH',
    'STRATA_ROUTER_W32_NOSPILL', 'STRATA_L2_PF', 'STRATA_SSE_COALESCE_FIRST',
    'STRATA_HIP_SPLIT_GREEDY', 'STRATA_HIP_WARP_Q8K', 'STRATA_GFX1101_EW_FUSE',
    'STRATA_RDNA3_SCOPED_DOORBELL', 'STRATA_GFX1101_MOE_VEC4', 'STRATA_PCIE_MIN1'
)

function Reset-OptEnv {
    foreach ($k in $allSwitches) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    $env:HIP_VISIBLE_DEVICES    = '0'
    $env:GPU_MAX_HW_QUEUES      = '1'
    $env:STRATA_GFX1101_V7      = '1'
    $env:STRATA_RESIDENT_PIN    = '1'
    $env:STRATA_PARTIAL_PIN     = '1'
    $env:STRATA_PARTIAL_PIN_GIB = '13.42'
    $env:STRATA_PLE_RAM_NOPIN   = '1'
    $env:STRATA_SSD_KEEPALIVE   = '0'
}

$profiles = @(
    @{ Name = 'A_Baseline_OFF'; Env = @{} },
    @{ Name = 'B_PR9_P0_Fixes'; Env = @{
        STRATA_GR_UP75='1'; STRATA_PF_MOE_FUSED_DEQUANT='1'; STRATA_WIN_SINGLE_GPU_PIN_BUDGET='1';
        STRATA_GFX1101_KV_IC='1'; STRATA_PLE_SIMD_FIX='1'; STRATA_HIP_DEQUANT_WIDE='1';
        STRATA_ROPE_FAST_BUILD='1'; STRATA_ROUTER_256_NATIVE='1'; STRATA_HIP_FAST_EVENTS='1'
    }},
    @{ Name = 'C_PR9_PR10_Full'; Env = @{
        STRATA_GR_UP75='1'; STRATA_PF_MOE_FUSED_DEQUANT='1'; STRATA_WIN_SINGLE_GPU_PIN_BUDGET='1';
        STRATA_GFX1101_KV_IC='1'; STRATA_PLE_SIMD_FIX='1'; STRATA_HIP_DEQUANT_WIDE='1';
        STRATA_ROPE_FAST_BUILD='1'; STRATA_ROUTER_256_NATIVE='1'; STRATA_HIP_FAST_EVENTS='1';
        STRATA_ROUTER_W32_NOSPILL='1'; STRATA_L2_PF='3'; STRATA_HIP_SPLIT_GREEDY='1';
        STRATA_HIP_WARP_Q8K='1'; STRATA_GFX1101_EW_FUSE='1'; STRATA_RDNA3_SCOPED_DOORBELL='1';
        STRATA_GFX1101_MOE_VEC4='1'; STRATA_PCIE_MIN1='0'
    }}
)

$baseArgs = @(
    '--pack', $PackPath,
    '--ple-gguf', $PleGguf,
    '--ple-io', 'ram',
    '--resident-experts',
    '--kv', 'int8',
    '--expert-cache', 'auto',
    '--vram-reserve-mib', '1280',
    '--pcie-frac', '0.35',
    '--pool-workers', "$PoolWorkers",
    '--spec', '0',
    '--temp', '0',
    '--max-tokens', "$MaxTokens",
    '--prompt', $Prompt
)
if (Test-Path $JaHeadGguf) { $baseArgs += @('--native-head-gguf', $JaHeadGguf) }

$results = @()
$baselineOut = $null
foreach ($prof in $profiles) {
    Reset-OptEnv
    foreach ($kv in $prof.Env.GetEnumerator()) { Set-Item "Env:$($kv.Key)" $kv.Value }
    Write-Host "`n=== Running $($prof.Name) ===" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $outLines = & $StrataExe @baseArgs 2>&1
    $sw.Stop()
    $text = ($outLines | Out-String).Trim()
    $toks = if ($text -match '(\d+(?:\.\d+)?)\s*tok/s') { [double]$Matches[1] } else { [math]::Round($MaxTokens / $sw.Elapsed.TotalSeconds, 2) }
    if ($null -eq $baselineOut) { $baselineOut = $text; $parity = 'REF' }
    else { $parity = if ($text -eq $baselineOut) { 'EXACT' } else { 'DIFF_CHECK_LOG' } }
    Write-Host ("[{0}] Wall={1:N2}s | Est={2:N2} tok/s | Parity={3}" -f $prof.Name, $sw.Elapsed.TotalSeconds, $toks, $parity) -ForegroundColor Green
    $results += [PSCustomObject]@{ Profile = $prof.Name; WallSec = [math]::Round($sw.Elapsed.TotalSeconds, 3); TokPerSec = $toks; Parity = $parity }
}

$outDir = Join-Path (Get-Location).Path 'bench-results'
if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir | Out-Null }
$csvPath = Join-Path $outDir ("bench_pr9_pr10_{0}.csv" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
$results | Export-Csv -NoTypeInformation -Path $csvPath
$results | Format-Table -AutoSize
Write-Host "Saved A/B summary to: $csvPath" -ForegroundColor Yellow
