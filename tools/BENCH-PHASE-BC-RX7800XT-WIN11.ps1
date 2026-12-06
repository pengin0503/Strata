#Requires -Version 5.1
<#
.SYNOPSIS
    Phase B & C RX 7800 XT (gfx1101, Win11 / ROCm 10.2) 1-var A/B Verification Runner.
    Benchmarks each breakthrough opt-in switch in isolation against Step 17 baseline (SPLITK + IQ3S_MT1):
      - Arm 0 (base): all Phase B/C switches OFF (verifies Delta-KLD = 0.0)
      - Arm 1 (b1_pf_hc_fuse):       STRATA_PF_HC_FUSE=1       (Prefill HC down+silu+inject + up+mix WMMA/LDS fusion)
      - Arm 2 (b2_rdna3_bf16_fa):    STRATA_RDNA3_BF16_FA=1    (QSA Prefill native RDNA3 BF16 Wave32 WMMA FA)
      - Arm 3 (c1_cold_dyn_topk):    STRATA_COLD_DYNAMIC_TOPK=1 (Standalone cold-miss-only tail pruning + renorm)
      - Arm 4 (c2_mtp_cum_p):        STRATA_MTP_CUM_P=0.25     (Lossless cumulative survival-prob MTP cutoff)
      - Arm 5 (combo_bc):            All Phase B/C switches combined
#>
[CmdletBinding()]
param(
    [string]$StrataExe = 'K:\Strata\build-gfx1101-verify\strata.exe',
    [string]$ModelDir = 'K:\Qwen4-35B-A3B\strata-iq3s',
    [string]$MtpDir = 'K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4',
    [string]$FixedBaseDir = 'K:\Strata\bench-results\opt_sweep_phase2\base_w9',
    [string]$OutDir = 'K:\Strata\bench-results\breakthrough_phase_bc',
    [int]$MaxCtx = 32768,
    [int]$PrefillChunk = 16384,
    [int]$GenTokens = 256,
    [switch]$PrefillTiming,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Hard RX 7800 XT invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0'
$env:STRATA_HIP_GRAPH = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'
$env:STRATA_WMMA_SPLITK_HINTS = '1'
$env:STRATA_IQ3S_MT1 = '1'

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

$managedVars = @(
    'STRATA_PF_HC_FUSE',
    'STRATA_RDNA3_BF16_FA',
    'STRATA_COLD_DYNAMIC_TOPK',
    'STRATA_MTP_CUM_P',
    'STRATA_PREFILL_TIMING'
)

$arms = @(
    @{ Name = '00_base_off';      Env = @{} },
    @{ Name = '01_b1_pf_hc_fuse'; Env = @{ STRATA_PF_HC_FUSE = '1' } },
    @{ Name = '02_b2_bf16_fa';    Env = @{ STRATA_RDNA3_BF16_FA = '1' } },
    @{ Name = '03_c1_cold_topk';  Env = @{ STRATA_COLD_DYNAMIC_TOPK = '1' } },
    @{ Name = '04_c2_mtp_cum_p';  Env = @{ STRATA_MTP_CUM_P = '0.25' } },
    @{ Name = '05_combo_bc';      Env = @{
            STRATA_PF_HC_FUSE = '1'
            STRATA_RDNA3_BF16_FA = '1'
            STRATA_COLD_DYNAMIC_TOPK = '1'
            STRATA_MTP_CUM_P = '0.25'
        }
    }
)

$jaPrompt = '日本語でAMD RDNA3アーキテクチャのWave32と64MiB Infinity CacheがLLM推論のメモリ帯域ボトルネックに与える影響を技術的に詳しく解説してください。'
$codePrompt = 'Write a high-performance C++17 lock-free single-producer single-consumer ring buffer with 64-byte cache-line alignment and unit tests.'

foreach ($arm in $arms) {
    foreach ($v in $managedVars) {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
    foreach ($kv in $arm.Env.GetEnumerator()) {
        Set-Item "Env:$($kv.Key)" $kv.Value
    }
    if ($PrefillTiming) {
        $env:STRATA_PREFILL_TIMING = '1'
    }

    foreach ($case in @(
        @{ Tag = 'ja';   Prompt = $jaPrompt;   Prefill = 4096 },
        @{ Tag = 'code'; Prompt = $codePrompt; Prefill = 4096 }
    )) {
        $argsList = @(
            '--model', $ModelDir,
            '--mtp', $MtpDir,
            '--spec', '3',
            '--kv', 'int8',
            '--ctx', "$MaxCtx",
            '--prefill', "$($case.Prefill)",
            '--temp', '0',
            '--seed', '42',
            '--max-tokens', "$GenTokens",
            '--prompt', $case.Prompt
        )
        $runName = "$($arm.Name)_$($case.Tag)"
        Write-Host "`n=== [Phase B/C] $runName ===" -ForegroundColor Cyan
        if ($DryRun) {
            Write-Host "  ENV: $($arm.Env | ConvertTo-Json -Compress)"
            Write-Host "  CMD: $StrataExe $($argsList -join ' ')"
            continue
        }
        if (-not (Test-Path $StrataExe)) {
            throw "Missing $StrataExe. Rebuild strata.exe on feat/rx7800xt-breakthrough-phase-abc first."
        }
        $logPath = Join-Path $OutDir "$runName.log"
        & $StrataExe @argsList 2>&1 | Tee-Object -FilePath $logPath
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "$runName exited with code $LASTEXITCODE"
        }
    }
}

Write-Host "`n[Phase B/C] Sweep completed. Verify Delta-KLD <= 0.005 against $FixedBaseDir (never rebase)." -ForegroundColor Green
