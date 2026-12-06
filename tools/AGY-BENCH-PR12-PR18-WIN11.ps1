#Requires -Version 5.1
<#
.SYNOPSIS
    PR #18 Package K3: AGY-Friendly Windows 11 Fixed-Baseline Benchmark & KLD Gate Runner
    for pengin0503/Strata (AMD Radeon RX 7800 XT gfx1101 + Ryzen 7 9700X).

.DESCRIPTION
    Runs a concise 3-profile benchmark matrix against an immutable FIXED baseline
    (never rebasing Wave N onto Wave N-1) and feeds results directly into
    tools/agy_kld_gate_ledger.py for Gold/Silver/Reject tiering and hardware safety checks.

    Matrix:
      1) Fixed Baseline (all new PR #16/#18 switches OFF, or loaded from -FixedBaselineJson)
      2) PR #16 Zero-KLD Attack Pack
      3) PR #18 KLD-Gated Speed Pack (PR #16 pack + cold dynamic top-k + mixed cold quant)

.EXAMPLE
    .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -DryRun
.EXAMPLE
    .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -ModelPath "K:\Models\Qwen4-35B-A3B-Balanced\Qwen4-35B-A3B-Balanced.strata" -OutDir ".\bench-results\pr18"
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$ModelPath          = "K:\Models\Qwen4-35B-A3B-Balanced\Qwen4-35B-A3B-Balanced.strata",
    [string]$OutDir             = ".\bench-results\agy-pr12-pr18",
    [string]$FixedBaselineJson  = "",
    [string]$StrataExe          = ".\engine\build\hip-win11-gfx1101-zen5\strata.exe",
    [string]$PleGguf            = "K:\Models\Qwen4-35B-A3B-Balanced\Qwen4-35B-A3B-Balanced-PLE-Q4.gguf",
    [string]$JaHeadGguf         = "K:\Models\Qwen4-35B-A3B-Balanced\output-head-ja-q8_0.gguf",
    [string]$PythonExe          = "python",
    [string]$LedgerScript       = ".\tools\agy_kld_gate_ledger.py",
    [int]$MaxTokens             = 128,
    [int]$PoolWorkers           = 6,
    [string]$Prompt             = "Explain the memory hierarchy of AMD RDNA3 (gfx1101) and how 64MB Infinity Cache helps LLM decode in 5 concise bullet points."
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ===========================================================================
# CRITICAL HARDWARE SAFETY INVARIANT (Windows 11 RX 7800 XT)
# GPU_MAX_HW_QUEUES MUST be unset (=1 degrades 16K prefill by -38.1%).
# ===========================================================================
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue

$pr16ZeroKldSwitches = [ordered]@{
    STRATA_LAYER_KNAPSACK_CACHE   = '1'
    STRATA_ZEN5_LARGE_PAGES       = '1'
    STRATA_GFX11_PERSISTENT_LAYER = '1'
    STRATA_ZERO_SYNC_DECODE       = '1'
    STRATA_MTP_EXPERT_PREFETCH    = '1'
    STRATA_ZERO_COPY_MOE_MAILBOX  = '1'
    STRATA_GFX11_GDDR6_MAXBW      = '1'
}

$pr18KldGatedSwitches = [ordered]@{
    STRATA_LAYER_KNAPSACK_CACHE   = '1'
    STRATA_ZEN5_LARGE_PAGES       = '1'
    STRATA_GFX11_PERSISTENT_LAYER = '1'
    STRATA_ZERO_SYNC_DECODE       = '1'
    STRATA_MTP_EXPERT_PREFETCH    = '1'
    STRATA_ZERO_COPY_MOE_MAILBOX  = '1'
    STRATA_GFX11_GDDR6_MAXBW      = '1'
    STRATA_COLD_DYNAMIC_TOPK      = '1'
    STRATA_MIXED_COLD_QUANT       = '1'
}

$allManagedSwitches = @(
    'STRATA_LAYER_KNAPSACK_CACHE',
    'STRATA_ZEN5_LARGE_PAGES',
    'STRATA_GFX11_PERSISTENT_LAYER',
    'STRATA_ZERO_SYNC_DECODE',
    'STRATA_MTP_EXPERT_PREFETCH',
    'STRATA_ZERO_COPY_MOE_MAILBOX',
    'STRATA_GFX11_GDDR6_MAXBW',
    'STRATA_COLD_DYNAMIC_TOPK',
    'STRATA_MIXED_COLD_QUANT'
)

function Reset-StrataBenchEnv {
    foreach ($k in $allManagedSwitches) {
        Remove-Item "Env:$k" -ErrorAction SilentlyContinue
    }
    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
    $env:HIP_VISIBLE_DEVICES     = '0'
    $env:STRATA_GFX1101_V7       = '1'
    $env:STRATA_RESIDENT_PIN     = '1'
    $env:STRATA_PARTIAL_PIN      = '1'
    $env:STRATA_PARTIAL_PIN_GIB  = '13.42'
    $env:STRATA_HIP_SAFE_CAP_MIB = '14848'
    $env:STRATA_PLE_RAM_NOPIN    = '1'
    $env:STRATA_SSD_KEEPALIVE    = '0'
}

function Parse-MetricOrDefault {
    param(
        [string]$Text,
        [string]$Pattern,
        [double]$DefaultValue
    )
    if ($Text -match $Pattern) {
        return [double]$Matches[1]
    }
    return $DefaultValue
}

$profiles = @(
    [ordered]@{
        Name     = '01_Fixed_Baseline_OFF'
        Wave     = 0
        PrTag    = 'Baseline'
        Switches = [ordered]@{}
        Notes    = 'Immutable fixed baseline (all PR #16/#18 switches OFF)'
    },
    [ordered]@{
        Name     = '02_PR16_ZeroKLD_AttackPack'
        Wave     = 1
        PrTag    = 'PR #16'
        Switches = $pr16ZeroKldSwitches
        Notes    = 'PR #16 Zero-KLD Attack Pack (7 switches ON)'
    },
    [ordered]@{
        Name     = '03_PR18_KLDGated_SpeedPack'
        Wave     = 2
        PrTag    = 'PR #18'
        Switches = $pr18KldGatedSwitches
        Notes    = 'PR #18 KLD-Gated Speed Pack (PR #16 + Cold Dynamic Top-K + Mixed Cold Quant)'
    }
)

if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}
$resolvedOutDir = (Resolve-Path $OutDir).Path
$timestamp      = Get-Date -Format 'yyyyMMdd_HHmmss'

$baselinePath   = if ($FixedBaselineJson -and $FixedBaselineJson.Trim() -ne '') {
    $FixedBaselineJson
} else {
    Join-Path $resolvedOutDir "fixed_baseline_$timestamp.json"
}
$candidatesPath = Join-Path $resolvedOutDir "candidates_$timestamp.json"
$ledgerJsonPath = Join-Path $resolvedOutDir "agy_kld_ledger_$timestamp.json"
$ledgerMdPath   = Join-Path $resolvedOutDir "agy_kld_ledger_$timestamp.md"

$baseArgs = @(
    '--pack', $ModelPath,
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
if (Test-Path $PleGguf)    { $baseArgs += @('--ple-gguf', $PleGguf) }
if (Test-Path $JaHeadGguf) { $baseArgs += @('--native-head-gguf', $JaHeadGguf) }

Write-Host "=== Strata PR #12-#18 AGY Fixed-Baseline Runner (Win11 RX 7800 XT + 9700X) ===" -ForegroundColor Cyan
Write-Host "ModelPath         : $ModelPath"
Write-Host "OutDir            : $resolvedOutDir"
Write-Host "FixedBaselineJson : $baselinePath"
Write-Host "DryRun            : $DryRun"
Write-Host "GPU_MAX_HW_QUEUES : <UNSET (enforced)>" -ForegroundColor Green

if (-not $DryRun) {
    if (-not (Test-Path $StrataExe)) {
        throw "strata.exe not found: $StrataExe (build Strata first or pass -StrataExe / -DryRun)"
    }
    if (-not (Test-Path $ModelPath)) {
        throw "ModelPath not found: $ModelPath"
    }
}

$useExistingBaseline = ($FixedBaselineJson -and (Test-Path $FixedBaselineJson))
$baselineRecord      = $null
$candidateRecords    = New-Object System.Collections.Generic.List[object]

foreach ($prof in $profiles) {
    if ($prof.Wave -eq 0 -and $useExistingBaseline) {
        Write-Host "`n[SKIP] Reusing existing immutable Fixed Baseline: $FixedBaselineJson" -ForegroundColor Yellow
        continue
    }

    Reset-StrataBenchEnv
    foreach ($kv in $prof.Switches.GetEnumerator()) {
        Set-Item "Env:$($kv.Key)" $kv.Value
    }

    Write-Host "`n--- Profile [$($prof.Wave)] $($prof.Name) ($($prof.PrTag)) ---" -ForegroundColor Cyan
    if ($prof.Switches.Count -eq 0) {
        Write-Host "  Switches: (none - Fixed Baseline OFF)"
    } else {
        foreach ($kv in $prof.Switches.GetEnumerator()) {
            Write-Host ("  ENV {0}={1}" -f $kv.Key, $kv.Value) -ForegroundColor DarkGray
        }
    }

    if ($DryRun) {
        $simToks = switch ($prof.Wave) {
            0 { 42.50 }
            1 { 47.80 }
            default { 51.20 }
        }
        $simKld = switch ($prof.Wave) {
            0 { 0.010000 }
            1 { 0.010400 }
            default { 0.013200 }
        }
        $simVram = switch ($prof.Wave) {
            0 { 13824.0 }
            1 { 14120.0 }
            default { 14480.0 }
        }
        Write-Host ("  [DRY-RUN] Would invoke: {0} {1}" -f $StrataExe, ($baseArgs -join ' ')) -ForegroundColor DarkYellow
        Write-Host ("  [DRY-RUN] Sample metrics: {0:N2} tok/s | KLD={1:N6} | VRAM={2:N1} MiB" -f $simToks, $simKld, $simVram) -ForegroundColor Green

        $record = [ordered]@{
            name          = $prof.Name
            wave          = $prof.Wave
            pr_tag        = $prof.PrTag
            tok_per_s     = $simToks
            kld           = $simKld
            peak_vram_mib = $simVram
            switches      = $prof.Switches
            env           = @{}
            notes         = "$($prof.Notes) [DRY-RUN]"
        }
    } else {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $outLines = & $StrataExe @baseArgs 2>&1
        $sw.Stop()
        $text = ($outLines | Out-String).Trim()

        $logPath = Join-Path $resolvedOutDir ("{0}_{1}.log" -f $prof.Name, $timestamp)
        Set-Content -Path $logPath -Value $text -Encoding UTF8

        $fallbackToks = if ($sw.Elapsed.TotalSeconds -gt 0) {
            [math]::Round($MaxTokens / $sw.Elapsed.TotalSeconds, 2)
        } else { 0.0 }

        $toks = Parse-MetricOrDefault -Text $text -Pattern '(\d+(?:\.\d+)?)\s*tok/s' -DefaultValue $fallbackToks
        $kld  = Parse-MetricOrDefault -Text $text -Pattern '(?:mean_)?kld\s*[:=]\s*(\d+(?:\.\d+)?)' -DefaultValue 0.0
        $vram = Parse-MetricOrDefault -Text $text -Pattern 'peak[_\s-]*vram(?:_mib)?\s*[:=]\s*(\d+(?:\.\d+)?)' -DefaultValue 13824.0

        Write-Host ("  Wall={0:N2}s | Speed={1:N2} tok/s | KLD={2:N6} | PeakVRAM={3:N1} MiB" -f $sw.Elapsed.TotalSeconds, $toks, $kld, $vram) -ForegroundColor Green

        $capturedEnv = @{}
        if (Test-Path Env:GPU_MAX_HW_QUEUES) {
            $capturedEnv['GPU_MAX_HW_QUEUES'] = $env:GPU_MAX_HW_QUEUES
        }

        $record = [ordered]@{
            name          = $prof.Name
            wave          = $prof.Wave
            pr_tag        = $prof.PrTag
            tok_per_s     = $toks
            kld           = $kld
            peak_vram_mib = $vram
            switches      = $prof.Switches
            env           = $capturedEnv
            notes         = $prof.Notes
        }
    }

    if ($prof.Wave -eq 0) {
        $baselineRecord = $record
    } else {
        $candidateRecords.Add($record) | Out-Null
    }
}

if (-not $useExistingBaseline -and $null -ne $baselineRecord) {
    $baselineRecord | ConvertTo-Json -Depth 6 | Set-Content -Path $baselinePath -Encoding UTF8
    Write-Host "`nSaved immutable Fixed Baseline JSON: $baselinePath" -ForegroundColor Yellow
}

$candidateRecords | ConvertTo-Json -Depth 6 | Set-Content -Path $candidatesPath -Encoding UTF8
Write-Host "Saved candidate measurements JSON : $candidatesPath" -ForegroundColor Yellow

$ledgerArgs = @(
    $LedgerScript,
    '--baseline', $baselinePath,
    '--candidates', $candidatesPath,
    '--out-json', $ledgerJsonPath,
    '--out-md', $ledgerMdPath,
    '--check-live-env'
)

Write-Host "`n=== Running Fixed-Baseline KLD Gate Ledger ===" -ForegroundColor Cyan
Write-Host ("Command: {0} {1}" -f $PythonExe, ($ledgerArgs -join ' ')) -ForegroundColor DarkGray

if (Test-Path $LedgerScript) {
    & $PythonExe @ledgerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "agy_kld_gate_ledger.py exited with code $LASTEXITCODE"
    }
    Write-Host "`nLedger JSON : $ledgerJsonPath" -ForegroundColor Green
    Write-Host "Ledger MD   : $ledgerMdPath" -ForegroundColor Green
} else {
    Write-Warning "Ledger script not found at '$LedgerScript'. Run manually once positioned in repo root."
}
