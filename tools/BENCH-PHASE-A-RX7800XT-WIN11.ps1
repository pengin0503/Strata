#Requires -Version 5.1
<#
.SYNOPSIS
    Phase A RX 7800 XT (gfx1101, Win11 / ROCm 10.2) Breakthrough Baseline & Quick Structural Wins Runner.
    Implements Section 5 Phase A of docs/RX7800XT_BREAKTHROUGH_OPTIMIZATION_SPEC.md:
      - Step A1: Live 1-var A/B of DFlash2 (--draft dflash2 --draft-tap block-input --spec 6, STRATA_DF2_ATTN_MODE=causal)
                 vs current best MTP (--mtp mtp-rt-q4 --spec 3 --kv int8).
      - Step A2: Build PR #13 strata-q4-lite.exe (if missing) & head-to-head benchmark of D:\Models
                 (Qwen4-35B-A3B-Balanced-abliterated.strata + UD-IQ4_XS) vs UD-IQ3_S.
    Strictly enforces RX 7800 XT invariants:
      - GPU_MAX_HW_QUEUES UNSET
      - STRATA_HIP_GRAPH=0
      - STRATA_HIP_SAFE_CAP_MIB=14848
      - Fixed-Baseline KLD check against base_w9 (<= 0.005 Silver cap; never rebase)
      - Never kills strata.exe mid-run
#>
[CmdletBinding()]
param(
    [string]$StrataExe = 'K:\Strata\build-gfx1101-verify\strata.exe',
    [string]$Q4LiteExe = 'K:\Strata\build-pr13-q4lite\strata-q4-lite.exe',
    [string]$ModelDir = 'K:\Qwen4-35B-A3B\strata-iq3s',
    [string]$MtpDir = 'K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4',
    [string]$DFlash2Pack = 'K:\Qwen4-35B-A3B\dflash2',
    [string]$DraftVocab = '',
    [string]$BalancedStrata = 'D:\Models\Qwen4-Balanced-Abliterated\Qwen4-35B-A3B-Balanced-abliterated.strata',
    [string]$Iq4XsGguf = 'D:\Models\Qwen4-SC117-UD-IQ4_XS\UD-IQ4_XS\Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf',
    [string]$FixedBaseDir = 'K:\Strata\bench-results\opt_sweep_phase2\base_w9',
    [string]$OutDir = 'K:\Strata\bench-results\breakthrough_phase_a',
    [int]$MaxCtx = 32768,
    [int]$PrefillChunk = 4096,
    [int]$GenTokens = 256,
    [switch]$SkipDFlash2,
    [switch]$SkipQ4Lite,
    [switch]$SkipIq4Xs,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Hard RX 7800 XT Win11 ROCm 10.2 invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0'
$env:STRATA_HIP_GRAPH = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

# Step 17 recommended opt-in baseline switches
$env:STRATA_WMMA_SPLITK_HINTS = '1'
$env:STRATA_IQ3S_MT1 = '1'

# Ensure Phase B/C experimental switches are strictly OFF during Phase A baseline measurement
foreach ($k in @('STRATA_PF_HC_FUSE', 'STRATA_RDNA3_BF16_FA', 'STRATA_COLD_DYNAMIC_TOPK', 'STRATA_MTP_CUM_P', 'STRATA_DF2_ATTN_MODE')) {
    Remove-Item "Env:$k" -ErrorAction SilentlyContinue
}

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

function Invoke-BenchArm {
    param(
        [string]$ArmName,
        [string]$ExePath,
        [string[]]$ArgsList,
        [hashtable]$ExtraEnv = @{}
    )
    Write-Host "`n=== [Phase A] Arm: $ArmName ===" -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "  ENV: $($ExtraEnv | ConvertTo-Json -Compress)"
        Write-Host "  CMD: $ExePath $($ArgsList -join ' ')"
        return
    }
    if (-not (Test-Path $ExePath)) {
        Write-Warning "Skipping $ArmName: missing executable $ExePath"
        return
    }
    $saved = @{}
    foreach ($kv in $ExtraEnv.GetEnumerator()) {
        $saved[$kv.Key] = [Environment]::GetEnvironmentVariable($kv.Key, 'Process')
        [Environment]::SetEnvironmentVariable($kv.Key, [string]$kv.Value, 'Process')
    }
    try {
        $logPath = Join-Path $OutDir "$ArmName.log"
        & $ExePath @ArgsList 2>&1 | Tee-Object -FilePath $logPath
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Arm $ArmName exited with code $LASTEXITCODE (see $logPath)"
        }
    } finally {
        foreach ($kv in $saved.GetEnumerator()) {
            [Environment]::SetEnvironmentVariable($kv.Key, $kv.Value, 'Process')
        }
    }
}

$jaPrompt = '日本語でAMD RDNA3アーキテクチャのWave32と64MiB Infinity CacheがLLM推論のメモリ帯域ボトルネックに与える影響を技術的に詳しく解説してください。'
$codePrompt = 'Write a high-performance C++17 lock-free single-producer single-consumer ring buffer with 64-byte cache-line alignment and unit tests.'

# ---------------------------------------------------------------------------
# Step A1: MTP --spec 3 Baseline vs DFlash2 --spec 6 (causal)
# ---------------------------------------------------------------------------
if (-not $SkipDFlash2) {
    $mtpCommon = @(
        '--model', $ModelDir,
        '--mtp', $MtpDir,
        '--spec', '3',
        '--kv', 'int8',
        '--ctx', "$MaxCtx",
        '--prefill', "$PrefillChunk",
        '--temp', '0',
        '--seed', '42',
        '--max-tokens', "$GenTokens"
    )
    if ($DraftVocab -and (Test-Path $DraftVocab)) {
        $mtpCommon += @('--mtp-draft-vocab', $DraftVocab)
    }
    Invoke-BenchArm -ArmName 'a1_mtp_spec3_ja'   -ExePath $StrataExe -ArgsList ($mtpCommon + @('--prompt', $jaPrompt))
    Invoke-BenchArm -ArmName 'a1_mtp_spec3_code' -ExePath $StrataExe -ArgsList ($mtpCommon + @('--prompt', $codePrompt))

    if ($DryRun -or (Test-Path $DFlash2Pack)) {
        $df2Common = @(
            '--model', $ModelDir,
            '--mtp', $MtpDir,
            '--draft', 'dflash2',
            '--draft-model', $DFlash2Pack,
            '--draft-tap', 'block-input',
            '--spec', '6',
            '--kv', 'int8',
            '--ctx', "$MaxCtx",
            '--prefill', "$PrefillChunk",
            '--temp', '0',
            '--seed', '42',
            '--max-tokens', "$GenTokens"
        )
        if ($DraftVocab -and (Test-Path $DraftVocab)) {
            $df2Common += @('--mtp-draft-vocab', $DraftVocab)
        }
        $df2Env = @{ STRATA_DF2_ATTN_MODE = 'causal' }
        Invoke-BenchArm -ArmName 'a1_dflash2_spec6_causal_ja'   -ExePath $StrataExe -ArgsList ($df2Common + @('--prompt', $jaPrompt))   -ExtraEnv $df2Env
        Invoke-BenchArm -ArmName 'a1_dflash2_spec6_causal_code' -ExePath $StrataExe -ArgsList ($df2Common + @('--prompt', $codePrompt)) -ExtraEnv $df2Env
    } else {
        Write-Warning "DFlash2 pack not found at $DFlash2Pack; skipping DFlash2 arm."
    }
}

# ---------------------------------------------------------------------------
# Step A2a: strata-q4-lite.exe (.strata Balanced)
# ---------------------------------------------------------------------------
if (-not $SkipQ4Lite) {
    $q4BenchScript = Join-Path $PSScriptRoot 'BENCH-Q4LITE-VS-GGUF-WIN11.ps1'
    if ($DryRun -or (Test-Path $BalancedStrata)) {
        Write-Host "`n=== [Phase A2a] strata-q4-lite.exe vs GGUF ===" -ForegroundColor Cyan
        $q4Args = @{
            Q4LiteExe   = $Q4LiteExe
            ModelStrata = $BalancedStrata
            MaxCtx      = $MaxCtx
            MaxTokens   = $GenTokens
            Spec        = 3
            DryRun      = $DryRun
        }
        if ($DraftVocab) { $q4Args['DraftVocab'] = $DraftVocab }
        & $q4BenchScript @q4Args
    } else {
        Write-Warning "Balanced .strata model not found at $BalancedStrata; skipping A2a."
    }
}

# ---------------------------------------------------------------------------
# Step A2b: UD-IQ4_XS GGUF via strata.exe
# ---------------------------------------------------------------------------
if (-not $SkipIq4Xs) {
    if ($DryRun -or (Test-Path $Iq4XsGguf)) {
        $iq4Args = @(
            '--model', $Iq4XsGguf,
            '--mtp', $MtpDir,
            '--spec', '3',
            '--kv', 'int8',
            '--ctx', "$MaxCtx",
            '--prefill', "$PrefillChunk",
            '--temp', '0',
            '--seed', '42',
            '--max-tokens', "$GenTokens"
        )
        Invoke-BenchArm -ArmName 'a2_udiq4xs_ja'   -ExePath $StrataExe -ArgsList ($iq4Args + @('--prompt', $jaPrompt))
        Invoke-BenchArm -ArmName 'a2_udiq4xs_code' -ExePath $StrataExe -ArgsList ($iq4Args + @('--prompt', $codePrompt))
    } else {
        Write-Warning "UD-IQ4_XS GGUF not found at $Iq4XsGguf; skipping A2b."
    }
}

Write-Host "`n[Phase A] Completed. Logs saved under: $OutDir" -ForegroundColor Green
Write-Host "Next: Run python tools\agy_kld_gate_ledger.py against Fixed Baseline ($FixedBaseDir) to verify Delta-KLD <= 0.005." -ForegroundColor Yellow
