#Requires -Version 5.1
<#
.SYNOPSIS
    Wave N Package N1: AGY (Neon) JSON-First & One-Click Fixed-Baseline Benchmark Runner
    for pengin0503/Strata on Windows 11 (AMD Radeon RX 7800 XT gfx1101 + Ryzen 7 9700X).

.EXAMPLE
    .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly
.EXAMPLE
    .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly
.EXAMPLE
    .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Qwen4_27B_Dense -ModelPath "K:\Models\Qwen4-27B-Dense\Qwen4-27B-Dense.strata" -JsonOnly
#>
[CmdletBinding()]
param(
    [ValidateSet('Quick', 'Qwen4_27B_Dense', 'Full')]
    [string]$Preset             = 'Quick',
    [switch]$JsonOnly,
    [switch]$PreflightOnly,
    [switch]$Strict,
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

$callerHadForbiddenHwQueues = (Test-Path Env:GPU_MAX_HW_QUEUES) -and ($env:GPU_MAX_HW_QUEUES.Trim() -ne '')
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

$allManagedSwitches = @(
    'STRATA_LAYER_KNAPSACK_CACHE', 'STRATA_ZEN5_LARGE_PAGES', 'STRATA_GFX11_PERSISTENT_LAYER',
    'STRATA_ZERO_SYNC_DECODE', 'STRATA_MTP_EXPERT_PREFETCH', 'STRATA_ZERO_COPY_MOE_MAILBOX',
    'STRATA_GFX11_GDDR6_MAXBW', 'STRATA_COLD_DYNAMIC_TOPK', 'STRATA_MIXED_COLD_QUANT',
    'STRATA_ELASTIC_VRAM_REBALANCE', 'STRATA_QWEN4_27B_DENSE_PLANNER',
    'STRATA_RDNA3_MALL_PIN', 'STRATA_ONLINE_HOTSET_TRACKER', 'STRATA_PR18_PACK'
)

function Write-InfoLine {
    param([string]$Message, [string]$Color = 'White')
    if (-not $JsonOnly -and -not $PreflightOnly) { Write-Host $Message -ForegroundColor $Color }
}

function Emit-CompactJson {
    param([object]$Payload)
    Write-Output ($Payload | ConvertTo-Json -Depth 8 -Compress)
}

function Resolve-StrataExePath {
    param([string]$RequestedPath)
    if ($RequestedPath -and (Test-Path $RequestedPath)) { return (Resolve-Path $RequestedPath).Path }
    foreach ($cand in @('.\engine\build\hip-win11-gfx1101-zen5\strata.exe', '.\build\Release\strata.exe', '.\strata.exe')) {
        if (Test-Path $cand) { return (Resolve-Path $cand).Path }
    }
    return $RequestedPath
}

function Resolve-LedgerScriptPath {
    param([string]$RequestedPath)
    if ($RequestedPath -and (Test-Path $RequestedPath)) { return (Resolve-Path $RequestedPath).Path }
    $localFallback = Join-Path $PSScriptRoot 'agy_kld_gate_ledger.py'
    if (Test-Path $localFallback) { return (Resolve-Path $localFallback).Path }
    return $RequestedPath
}

function Reset-StrataBenchEnv {
    foreach ($k in $allManagedSwitches) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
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
    param([string]$Text, [string]$Pattern, [double]$DefaultValue)
    if ($Text -match $Pattern) { return [double]$Matches[1] }
    return $DefaultValue
}

function Get-PresetProfiles {
    param([string]$SelectedPreset)
    $quickProfiles = @(
        [ordered]@{ Name='01_Fixed_Baseline_OFF'; Wave=0; PrTag='Baseline'; Switches=[ordered]@{ STRATA_PR18_PACK='off' }; SimToks=42.50; SimKld=0.010000; SimVram=13824.0; Notes='Immutable fixed baseline (STRATA_PR18_PACK=off)' },
        [ordered]@{ Name='02_PR16_ZeroKLD'; Wave=1; PrTag='PR #16'; Switches=[ordered]@{ STRATA_PR18_PACK='zero_kld'; STRATA_LAYER_KNAPSACK_CACHE='1'; STRATA_ZEN5_LARGE_PAGES='1'; STRATA_GFX11_PERSISTENT_LAYER='1'; STRATA_ZERO_SYNC_DECODE='1'; STRATA_MTP_EXPERT_PREFETCH='1'; STRATA_ZERO_COPY_MOE_MAILBOX='1'; STRATA_GFX11_GDDR6_MAXBW='1' }; SimToks=47.80; SimKld=0.010300; SimVram=14120.0; Notes='PR #16 Zero-KLD Attack Pack' },
        [ordered]@{ Name='03_PR18_Gold_Pack'; Wave=2; PrTag='PR #18'; Switches=[ordered]@{ STRATA_PR18_PACK='gold'; STRATA_ELASTIC_VRAM_REBALANCE='1'; STRATA_RDNA3_MALL_PIN='1' }; SimToks=50.60; SimKld=0.010850; SimVram=14380.0; Notes='PR #18 Gold Pack (target delta_kld <= 0.001)' },
        [ordered]@{ Name='04_PR18_Silver_Pack'; Wave=3; PrTag='PR #18'; Switches=[ordered]@{ STRATA_PR18_PACK='silver'; STRATA_ELASTIC_VRAM_REBALANCE='1'; STRATA_RDNA3_MALL_PIN='1'; STRATA_ONLINE_HOTSET_TRACKER='1' }; SimToks=53.90; SimKld=0.013200; SimVram=14560.0; Notes='PR #18 Silver Pack (target delta_kld <= 0.005)' }
    )
    if ($SelectedPreset -eq 'Quick') { return $quickProfiles }
    if ($SelectedPreset -eq 'Qwen4_27B_Dense') {
        return @(
            [ordered]@{ Name='01_ZeroKldAsyncPcieStream'; Wave=0; PrTag='PR #18 (Wave L2)'; Switches=[ordered]@{ STRATA_PR18_PACK='zero_kld'; STRATA_ELASTIC_VRAM_REBALANCE='1'; STRATA_QWEN4_27B_DENSE_PLANNER='ZeroKldAsyncPcieStream' }; SimToks=21.40; SimKld=0.008000; SimVram=14180.0; Notes='Qwen4-27B Dense Zero-KLD PCIe Stream' },
            [ordered]@{ Name='02_GoldDynamicMixedVram'; Wave=1; PrTag='PR #18 (Wave L2)'; Switches=[ordered]@{ STRATA_PR18_PACK='gold'; STRATA_ELASTIC_VRAM_REBALANCE='1'; STRATA_QWEN4_27B_DENSE_PLANNER='GoldDynamicMixedVram'; STRATA_RDNA3_MALL_PIN='1' }; SimToks=24.90; SimKld=0.008850; SimVram=14420.0; Notes='Qwen4-27B Dense Gold 100% VRAM' },
            [ordered]@{ Name='03_SilverDynamicMixedVram'; Wave=2; PrTag='PR #18 (Wave L2)'; Switches=[ordered]@{ STRATA_PR18_PACK='silver'; STRATA_ELASTIC_VRAM_REBALANCE='1'; STRATA_QWEN4_27B_DENSE_PLANNER='SilverDynamicMixedVram'; STRATA_RDNA3_MALL_PIN='1'; STRATA_ONLINE_HOTSET_TRACKER='1' }; SimToks=27.60; SimKld=0.011400; SimVram=14590.0; Notes='Qwen4-27B Dense Silver 100% VRAM + 128K KV' }
        )
    }
    $ablations = @(
        [ordered]@{ Name='05_WaveL1_ElasticVramRebalance'; Wave=4; PrTag='PR #18 (Wave L1)'; Switches=[ordered]@{ STRATA_PR18_PACK='zero_kld'; STRATA_ELASTIC_VRAM_REBALANCE='1' }; SimToks=48.60; SimKld=0.010350; SimVram=14190.0; Notes='Wave L1 ablation' },
        [ordered]@{ Name='06_WaveL2_Qwen4_27B_DensePlanner'; Wave=5; PrTag='PR #18 (Wave L2)'; Switches=[ordered]@{ STRATA_PR18_PACK='zero_kld'; STRATA_QWEN4_27B_DENSE_PLANNER='1' }; SimToks=48.20; SimKld=0.010320; SimVram=14160.0; Notes='Wave L2 ablation' },
        [ordered]@{ Name='07_WaveM1_RDNA3_MALL_Pin'; Wave=6; PrTag='PR #18 (Wave M1)'; Switches=[ordered]@{ STRATA_PR18_PACK='zero_kld'; STRATA_RDNA3_MALL_PIN='1' }; SimToks=49.40; SimKld=0.010310; SimVram=14240.0; Notes='Wave M1 ablation' },
        [ordered]@{ Name='08_WaveM2_OnlineHotsetTracker'; Wave=7; PrTag='PR #18 (Wave M2)'; Switches=[ordered]@{ STRATA_PR18_PACK='zero_kld'; STRATA_ONLINE_HOTSET_TRACKER='1' }; SimToks=49.10; SimKld=0.010420; SimVram=14210.0; Notes='Wave M2 ablation' }
    )
    return @($quickProfiles + $ablations)
}

$resolvedStrataExe    = Resolve-StrataExePath -RequestedPath $StrataExe
$resolvedLedgerScript = Resolve-LedgerScriptPath -RequestedPath $LedgerScript
$pythonCmd            = Get-Command $PythonExe -ErrorAction SilentlyContinue
$strataExeOk          = [bool]($resolvedStrataExe -and (Test-Path $resolvedStrataExe))
$modelPathOk          = [bool]($ModelPath -and (Test-Path $ModelPath))
$pythonOk             = [bool]($null -ne $pythonCmd)
$ledgerScriptOk       = [bool]($resolvedLedgerScript -and (Test-Path $resolvedLedgerScript))
$hwQueuesUnsetNow     = -not (Test-Path Env:GPU_MAX_HW_QUEUES)

if ($PreflightOnly) {
    $pfFails = New-Object System.Collections.Generic.List[string]
    if (-not $strataExeOk)      { $pfFails.Add("MISSING_STRATA_EXE:$resolvedStrataExe") | Out-Null }
    if (-not $modelPathOk)      { $pfFails.Add("MISSING_MODEL_PATH:$ModelPath") | Out-Null }
    if (-not $pythonOk)         { $pfFails.Add("MISSING_PYTHON:$PythonExe") | Out-Null }
    if (-not $ledgerScriptOk)   { $pfFails.Add("MISSING_LEDGER_SCRIPT:$resolvedLedgerScript") | Out-Null }
    if (-not $hwQueuesUnsetNow) { $pfFails.Add("FORBIDDEN_ENV:GPU_MAX_HW_QUEUES_STILL_SET") | Out-Null }
    $pfOk = ($pfFails.Count -eq 0)
    $nextCmd = if ($pfOk) { ".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset $Preset -JsonOnly" } elseif (-not $strataExeOk) { "cmake --build .\engine\build\hip-win11-gfx1101-zen5 --config Release --target strata" } else { ".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly -ModelPath `"$ModelPath`"" }
    Emit-CompactJson -Payload ([ordered]@{
        schema_version='strata.agy_preflight.v1'; mode='preflight'; ok=$pfOk; preset=$Preset
        all_hardware_safe=$hwQueuesUnsetNow; gpu_max_hw_queues_unset=$hwQueuesUnsetNow; caller_had_hw_queues_set=$callerHadForbiddenHwQueues; strata_hip_safe_cap_mib=14848
        checks=[ordered]@{ strata_exe_ok=$strataExeOk; strata_exe=$resolvedStrataExe; model_path_ok=$modelPathOk; model_path=$ModelPath; python_ok=$pythonOk; ledger_script_ok=$ledgerScriptOk }
        failed_checks=@($pfFails); next_command=$nextCmd
    })
    if ($pfOk) { exit 0 } else { exit 1 }
}

$profiles = Get-PresetProfiles -SelectedPreset $Preset
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir -Force | Out-Null }
$resolvedOutDir = (Resolve-Path $OutDir).Path
$timestamp      = Get-Date -Format 'yyyyMMdd_HHmmss'

$baselinePath     = if ($FixedBaselineJson -and $FixedBaselineJson.Trim() -ne '') { $FixedBaselineJson } else { Join-Path $resolvedOutDir "fixed_baseline_${Preset}_$timestamp.json" }
$candidatesPath   = Join-Path $resolvedOutDir "candidates_${Preset}_$timestamp.json"
$ledgerJsonPath   = Join-Path $resolvedOutDir "agy_kld_ledger_${Preset}_$timestamp.json"
$ledgerMdPath     = Join-Path $resolvedOutDir "agy_kld_ledger_${Preset}_$timestamp.md"
$agySummaryTsPath = Join-Path $resolvedOutDir "agy_summary_${Preset}_$timestamp.json"
$agySummaryLatest = Join-Path $resolvedOutDir "agy_summary.json"

$baseArgs = @('--pack', $ModelPath, '--ple-io', 'ram', '--resident-experts', '--kv', 'int8', '--expert-cache', 'auto', '--vram-reserve-mib', '1280', '--pcie-frac', '0.35', '--pool-workers', "$PoolWorkers", '--spec', '0', '--temp', '0', '--max-tokens', "$MaxTokens", '--prompt', $Prompt)
if (Test-Path $PleGguf)    { $baseArgs += @('--ple-gguf', $PleGguf) }
if (Test-Path $JaHeadGguf) { $baseArgs += @('--native-head-gguf', $JaHeadGguf) }

$preRunErrors = New-Object System.Collections.Generic.List[string]
if (-not $DryRun) {
    if (-not $strataExeOk) { $preRunErrors.Add("MISSING_STRATA_EXE:$resolvedStrataExe") | Out-Null }
    if (-not $modelPathOk) { $preRunErrors.Add("MISSING_MODEL_PATH:$ModelPath") | Out-Null }
}
if (-not $pythonOk)       { $preRunErrors.Add("MISSING_PYTHON:$PythonExe") | Out-Null }
if (-not $ledgerScriptOk) { $preRunErrors.Add("MISSING_LEDGER_SCRIPT:$resolvedLedgerScript") | Out-Null }

if ($preRunErrors.Count -gt 0) {
    if ($JsonOnly) {
        Emit-CompactJson -Payload ([ordered]@{ schema_version='strata.agy_summary.v1'; mode='bench'; ok=$false; preset=$Preset; best_verdict='REJECT_HW_SAFETY'; best_profile=$null; best_tok_per_s=0.0; best_speedup_vs_fixed=0.0; best_delta_kld=0.0; recommended_env=[ordered]@{ STRATA_HIP_SAFE_CAP_MIB='14848' }; all_hardware_safe=$hwQueuesUnsetNow; failed_checks=@($preRunErrors); next_action="FIX PREFLIGHT ERRORS"; next_command=".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly" })
        exit 1
    }
    throw "Preflight failed: $($preRunErrors -join '; ')"
}

$useExistingBaseline = ($FixedBaselineJson -and (Test-Path $FixedBaselineJson))
$baselineRecord      = $null
$candidateRecords    = New-Object System.Collections.Generic.List[object]

foreach ($prof in $profiles) {
    if ($prof.Wave -eq 0 -and $useExistingBaseline) { continue }
    Reset-StrataBenchEnv
    foreach ($kv in $prof.Switches.GetEnumerator()) { Set-Item "Env:$($kv.Key)" $kv.Value }
    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
    $env:STRATA_HIP_SAFE_CAP_MIB = '14848'

    if ($DryRun) {
        $record = [ordered]@{ name=$prof.Name; wave=$prof.Wave; pr_tag=$prof.PrTag; tok_per_s=[double]$prof.SimToks; kld=[double]$prof.SimKld; peak_vram_mib=[double]$prof.SimVram; switches=$prof.Switches; env=@{}; notes="$($prof.Notes) [DRY-RUN]" }
    } else {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $outLines = & $resolvedStrataExe @baseArgs 2>&1
        $sw.Stop()
        $text = ($outLines | Out-String).Trim()
        Set-Content -Path (Join-Path $resolvedOutDir ("{0}_{1}_{2}.log" -f $Preset, $prof.Name, $timestamp)) -Value $text -Encoding UTF8
        $fallbackToks = if ($sw.Elapsed.TotalSeconds -gt 0) { [math]::Round($MaxTokens / $sw.Elapsed.TotalSeconds, 2) } else { 0.0 }
        $toks = Parse-MetricOrDefault -Text $text -Pattern '(\d+(?:\.\d+)?)\s*tok/s' -DefaultValue $fallbackToks
        $kld  = Parse-MetricOrDefault -Text $text -Pattern '(?:mean_)?kld\s*[:=]\s*(\d+(?:\.\d+)?)' -DefaultValue 0.0
        $vram = Parse-MetricOrDefault -Text $text -Pattern 'peak[_\s-]*vram(?:_mib)?\s*[:=]\s*(\d+(?:\.\d+)?)' -DefaultValue 13824.0
        $capturedEnv = @{}
        if (Test-Path Env:GPU_MAX_HW_QUEUES) { $capturedEnv['GPU_MAX_HW_QUEUES'] = $env:GPU_MAX_HW_QUEUES }
        $record = [ordered]@{ name=$prof.Name; wave=$prof.Wave; pr_tag=$prof.PrTag; tok_per_s=$toks; kld=$kld; peak_vram_mib=$vram; switches=$prof.Switches; env=$capturedEnv; notes=$prof.Notes }
    }
    if ($prof.Wave -eq 0) { $baselineRecord = $record } else { $candidateRecords.Add($record) | Out-Null }
}

if (-not $useExistingBaseline -and $null -ne $baselineRecord) { $baselineRecord | ConvertTo-Json -Depth 6 | Set-Content -Path $baselinePath -Encoding UTF8 }
$candidateRecords | ConvertTo-Json -Depth 6 | Set-Content -Path $candidatesPath -Encoding UTF8

$ledgerArgs = @($resolvedLedgerScript, '--baseline', $baselinePath, '--candidates', $candidatesPath, '--out-json', $ledgerJsonPath, '--out-md', $ledgerMdPath, '--out-agy-summary', $agySummaryTsPath, '--check-live-env')
if ($JsonOnly) { $ledgerArgs += '--json-only' }
if ($Strict)   { $ledgerArgs += '--strict' }

if ($JsonOnly) {
    $null = & $PythonExe @ledgerArgs 2>&1
    $ledgerExit = $LASTEXITCODE
    if (Test-Path $agySummaryTsPath) {
        Copy-Item -Path $agySummaryTsPath -Destination $agySummaryLatest -Force
        $summary = Get-Content -Path $agySummaryTsPath -Raw | ConvertFrom-Json
        Emit-CompactJson -Payload ([ordered]@{
            schema_version=$summary.schema_version; mode='bench'; preset=$Preset; dry_run=[bool]$DryRun; ok=[bool]$summary.ok
            best_verdict=$summary.best_verdict; best_profile=$summary.best_profile; best_gold_profile=$summary.best_gold_profile; best_overall_passing_profile=$summary.best_overall_passing_profile
            best_tok_per_s=$summary.best_tok_per_s; best_speedup_vs_fixed=$summary.best_speedup_vs_fixed; best_delta_kld=$summary.best_delta_kld
            recommended_env=$summary.recommended_env; all_hardware_safe=[bool]$summary.all_hardware_safe; failed_checks=@($summary.failed_checks)
            next_action=$summary.next_action; next_command=$summary.next_command; agy_summary_path=$agySummaryLatest; ledger_json_path=$ledgerJsonPath; ledger_md_path=$ledgerMdPath
        })
        exit $ledgerExit
    }
    Emit-CompactJson -Payload ([ordered]@{ schema_version='strata.agy_summary.v1'; mode='bench'; preset=$Preset; ok=$false; best_verdict='REJECT_HW_SAFETY'; best_profile=$null; best_tok_per_s=0.0; best_speedup_vs_fixed=0.0; best_delta_kld=0.0; recommended_env=[ordered]@{ STRATA_HIP_SAFE_CAP_MIB='14848' }; all_hardware_safe=$false; failed_checks=@("LEDGER_FAILED:exit_code=$ledgerExit"); next_action="Inspect ledger error"; next_command=".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly" })
    exit $(if ($ledgerExit -ne 0) { $ledgerExit } else { 1 })
}

& $PythonExe @ledgerArgs
$ledgerExit = $LASTEXITCODE
if (Test-Path $agySummaryTsPath) { Copy-Item -Path $agySummaryTsPath -Destination $agySummaryLatest -Force }
if ($ledgerExit -ne 0) { exit $ledgerExit }
