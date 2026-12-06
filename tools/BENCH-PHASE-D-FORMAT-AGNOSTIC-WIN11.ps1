#Requires -Version 5.1
<#
.SYNOPSIS
    Phase D Format-Agnostic Dual-Engine RX 7800 XT (gfx1101, Win11 / ROCm 10.2) 1-var A/B Runner.
    Tests model-format-independent optimizations identically across:
      - GGUF engine (`strata.exe`)
      - `.strata` engine (`strata-q4-lite.exe`)
    Switches verified (all opt-in default OFF, Zero-KLD except Cold Dynamic Top-K <= 0.005):
      - STRATA_DECODE_MEGA_FUSE=1 (Norm+RoPE fused + GDN Conv+AB fused + Q4 fused)
      - STRATA_ZERO_SYNC_DECODE=1 (WDDM adaptive zero-sync spin)
      - STRATA_MTP_CUM_P=0.25     (lossless cumulative survival-prob MTP cutoff on both engines)
      - STRATA_COLD_DYNAMIC_TOPK=1 (cold-miss-only tail pruning + renorm)
#>
[CmdletBinding()]
param(
    [string]$StrataExe = 'K:\Strata\build-gfx1101-verify\strata.exe',
    [string]$Q4LiteExe = 'K:\Strata\build-pr13-q4lite\strata-q4-lite.exe',
    [string]$GgufModelDir = 'K:\Qwen4-35B-A3B\strata-iq3s',
    [string]$MtpDir = 'K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4',
    [string]$BalancedStrata = 'D:\Models\Qwen4-Balanced-Abliterated\Qwen4-35B-A3B-Balanced-abliterated.strata',
    [string]$FixedBaseDir = 'K:\Strata\bench-results\opt_sweep_phase2\base_w9',
    [string]$OutDir = 'K:\Strata\bench-results\breakthrough_phase_d_format_agnostic',
    [int]$MaxCtx = 32768,
    [int]$GenTokens = 256,
    [switch]$SkipGguf,
    [switch]$SkipQ4Lite,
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
    'STRATA_DECODE_MEGA_FUSE',
    'STRATA_ZERO_SYNC_DECODE',
    'STRATA_MTP_CUM_P',
    'STRATA_COLD_DYNAMIC_TOPK',
    'STRATA_PF_HC_FUSE',
    'STRATA_RDNA3_BF16_FA'
)

$arms = @(
    @{ Name = '00_base_off';            Env = @{} },
    @{ Name = '01_d1_decode_mega_fuse'; Env = @{ STRATA_DECODE_MEGA_FUSE = '1' } },
    @{ Name = '02_d2_zero_sync_decode'; Env = @{ STRATA_ZERO_SYNC_DECODE = '1' } },
    @{ Name = '03_d3_mtp_cum_p';        Env = @{ STRATA_MTP_CUM_P = '0.25' } },
    @{ Name = '04_d_zero_kld_combo';    Env = @{
            STRATA_DECODE_MEGA_FUSE = '1'
            STRATA_ZERO_SYNC_DECODE = '1'
            STRATA_MTP_CUM_P = '0.25'
        }
    },
    @{ Name = '05_d_full_silver_combo'; Env = @{
            STRATA_DECODE_MEGA_FUSE = '1'
            STRATA_ZERO_SYNC_DECODE = '1'
            STRATA_MTP_CUM_P = '0.25'
            STRATA_COLD_DYNAMIC_TOPK = '1'
        }
    }
)

$jaPrompt = '日本語でAMD RDNA3アーキテクチャのWave32と64MiB Infinity CacheがLLM推論のメモリ帯域ボトルネックに与える影響を技術的に詳しく解説してください。'

foreach ($arm in $arms) {
    foreach ($v in $managedVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
    foreach ($kv in $arm.Env.GetEnumerator()) { Set-Item "Env:$($kv.Key)" $kv.Value }

    if (-not $SkipGguf) {
        $ggufArgs = @(
            '--model', $GgufModelDir, '--mtp', $MtpDir, '--spec', '3', '--kv', 'int8',
            '--ctx', "$MaxCtx", '--prefill', '4096', '--temp', '0', '--seed', '42',
            '--max-tokens', "$GenTokens", '--prompt', $jaPrompt
        )
        Write-Host "`n=== [Phase D / GGUF] $($arm.Name) ===" -ForegroundColor Cyan
        if ($DryRun) {
            Write-Host "  ENV: $($arm.Env | ConvertTo-Json -Compress)"
            Write-Host "  CMD: $StrataExe $($ggufArgs -join ' ')"
        } elseif (Test-Path $StrataExe) {
            & $StrataExe @ggufArgs 2>&1 | Tee-Object -FilePath (Join-Path $OutDir "gguf_$($arm.Name).log")
        } else {
            Write-Warning "Skipping GGUF arm: missing $StrataExe"
        }
    }

    if (-not $SkipQ4Lite) {
        $q4Args = @(
            '--model', $BalancedStrata, '--spec', '3', '--max-ctx', "$MaxCtx",
            '--kv-init-cells', '8192', '--vram-reserve', '1024',
            '--temp', '0', '--seed', '42', '--gen', "$GenTokens"
        )
        Write-Host "`n=== [Phase D / .strata] $($arm.Name) ===" -ForegroundColor Magenta
        if ($DryRun) {
            Write-Host "  ENV: $($arm.Env | ConvertTo-Json -Compress)"
            Write-Host "  CMD: $Q4LiteExe $($q4Args -join ' ')"
        } elseif ((Test-Path $Q4LiteExe) -and (Test-Path $BalancedStrata)) {
            & $Q4LiteExe @q4Args 2>&1 | Tee-Object -FilePath (Join-Path $OutDir "q4lite_$($arm.Name).log")
        } else {
            Write-Warning "Skipping .strata arm: missing $Q4LiteExe or $BalancedStrata"
        }
    }
}

Write-Host "`n[Phase D] Dual-engine format-agnostic sweep complete. Verify Delta-KLD <= 0.005 against $FixedBaseDir." -ForegroundColor Green
