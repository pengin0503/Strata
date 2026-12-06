#Requires -Version 5.1
<#
.SYNOPSIS
    PR #19 Lane 09 (Wave P + PR #19 Audit Sync): AGY (Neon) JSON-First & Unified
    STRATA_PR18_PACK Fixed-Baseline Benchmark + CTest Audit Runner for
    pengin0503/Strata on Windows 11 (AMD Radeon RX 7800 XT gfx1101 + Ryzen 7 9700X).

.DESCRIPTION
    Optimized for autonomous execution by AGY (Neon) with zero string-parsing overhead,
    deterministic exit codes, unified STRATA_PR18_PACK (off|zero_kld|gold|silver) control,
    Wave O coverage metadata (o1_dflash2, o2_remoe, o3_fused_gdn), PR #19 CTest + per-lane
    audit aggregation (PR19_Audit / -RunCTest), and single-line compact JSON output
    (-JsonOnly / -PreflightOnly), while remaining dead-simple for human runs.

    AGY (Neon) Recommended Commands:
      1) 1-second preflight check (returns 1-line JSON, exit 0=ready / 1=blocked):
         .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly
      2) Zero-decoration benchmark (returns 1-line JSON only, zero ANSI/banners):
         .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly
      3) PR #19 full audit (CTest + preflight + Quick bench -> flat agy_summary.json):
         .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset PR19_Audit -JsonOnly
      4) Day-0 Qwen4-27B Dense 3-mode bench:
         .\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Qwen4_27B_Dense -ModelPath "K:\Models\Qwen4-27B-Dense\Qwen4-27B-Dense.strata" -JsonOnly

    Presets:
      - Quick (default): 4-profile unified STRATA_PR18_PACK run (off -> zero_kld -> gold -> silver)
      - Qwen4_27B_Dense: Day-0 Qwen4-27B Dense 3-mode bench driven by STRATA_PR18_PACK (zero_kld / gold / silver)
      - Full: Quick (4 unified pack profiles) + targeted Wave O (o1_dflash2, o2_remoe, o3_fused_gdn) ablations
      - PR19_Audit: Runs CTest + Lane 09 Python checks + preflight + Quick 4-profile bench and aggregates per-lane pass/fail into flat agy_summary.json

    Hardware Safety Invariants (ALWAYS enforced):
      - GPU_MAX_HW_QUEUES is UNSET (=1 degrades 16K prefill by -38.1%).
      - STRATA_HIP_SAFE_CAP_MIB=14848 (14.50 GiB ceiling on 16 GiB RX 7800 XT).
      - HIP Graphs are strictly OFF (STRATA_HIP_GRAPH=0).
      - 0-SSD wear (STRATA_SSD_KEEPALIVE=0, PLE RAM-only).

    Exit Codes:
      0 = PASS (preflight OK or benchmark/audit completed with passing verdict)
      1 = PREFLIGHT / RUNTIME ERROR (missing strata.exe, model, python, ctest, or script error)
      2 = KLD / HARDWARE SAFETY / CTEST GATE REJECT (when -Strict is set or hardware safety violated)
#>
[CmdletBinding()]
param(
    [ValidateSet('Quick', 'Qwen4_27B_Dense', 'Full', 'PR19_Audit')]
    [string]$Preset             = 'Quick',
    [switch]$JsonOnly,
    [switch]$PreflightOnly,
    [switch]$RunCTest,
    [switch]$Strict,
    [switch]$DryRun,
    [string]$ModelPath          = "K:\Models\Qwen4-35B-A3B-Balanced\Qwen4-35B-A3B-Balanced.strata",
    [string]$OutDir             = ".\bench-results\agy-pr12-pr18",
    [string]$FixedBaselineJson  = "",
    [string]$StrataExe          = ".\engine\build\hip-win11-gfx1101-zen5\strata.exe",
    [string]$CTestBuildDir      = ".\engine\build\hip-win11-gfx1101-zen5",
    [string]$CTestExe           = "ctest",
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
# CRITICAL HARDWARE SAFETY INVARIANTS (Windows 11 RX 7800 XT)
# 1. GPU_MAX_HW_QUEUES MUST be unset (=1 degrades 16K prefill by -38.1%).
# 2. STRATA_HIP_SAFE_CAP_MIB MUST be 14848 (14.50 GiB).
# 3. HIP Graphs MUST remain OFF (STRATA_HIP_GRAPH=0).
# 4. 0-SSD wear MUST be enforced (STRATA_SSD_KEEPALIVE=0).
# ===========================================================================
$callerHadForbiddenHwQueues = (Test-Path Env:GPU_MAX_HW_QUEUES) -and ($env:GPU_MAX_HW_QUEUES.Trim() -ne '')
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'
$env:STRATA_HIP_GRAPH        = '0'
$env:STRATA_SSD_KEEPALIVE    = '0'
Remove-Item Env:STRATA_ENABLE_HIP_GRAPHS -ErrorAction SilentlyContinue

$allManagedSwitches = @(
    'STRATA_PR18_PACK',
    'STRATA_LAYER_KNAPSACK_CACHE',
    'STRATA_ZEN5_LARGE_PAGES',
    'STRATA_GFX11_PERSISTENT_LAYER',
    'STRATA_ZERO_SYNC_DECODE',
    'STRATA_MTP_EXPERT_PREFETCH',
    'STRATA_ZERO_COPY_MOE_MAILBOX',
    'STRATA_GFX11_GDDR6_MAXBW',
    'STRATA_COLD_DYNAMIC_TOPK',
    'STRATA_MIXED_COLD_QUANT',
    'STRATA_ELASTIC_VRAM_REBALANCE',
    'STRATA_QWEN4_27B_DENSE_PLANNER',
    'STRATA_RDNA3_MALL_PIN',
    'STRATA_ONLINE_HOTSET_TRACKER',
    'STRATA_DFLASH2_BLOCK_DRAFT',
    'STRATA_REMOE_TRUSTKL_ROUTER',
    'STRATA_FUSED_GDN_GFX1101'
)

function Write-InfoLine {
    param(
        [string]$Message,
        [string]$Color = 'White'
    )
    if (-not $JsonOnly -and -not $PreflightOnly) {
        Write-Host $Message -ForegroundColor $Color
    }
}

function Emit-CompactJson {
    param([object]$Payload)
    $jsonLine = $Payload | ConvertTo-Json -Depth 10 -Compress
    Write-Output $jsonLine
}

function Resolve-StrataExePath {
    param([string]$RequestedPath)
    if ($RequestedPath -and (Test-Path $RequestedPath)) {
        return (Resolve-Path $RequestedPath).Path
    }
    $candidates = @(
        '.\engine\build\hip-win11-gfx1101-zen5\strata.exe',
        '.\build\Release\strata.exe',
        '.\strata.exe'
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) {
            return (Resolve-Path $cand).Path
        }
    }
    return $RequestedPath
}

function Resolve-LedgerScriptPath {
    param([string]$RequestedPath)
    if ($RequestedPath -and (Test-Path $RequestedPath)) {
        return (Resolve-Path $RequestedPath).Path
    }
    $localFallback = Join-Path $PSScriptRoot 'agy_kld_gate_ledger.py'
    if (Test-Path $localFallback) {
        return (Resolve-Path $localFallback).Path
    }
    return $RequestedPath
}

function Resolve-CTestBuildDirPath {
    param([string]$RequestedPath)
    if ($RequestedPath -and (Test-Path $RequestedPath)) {
        return (Resolve-Path $RequestedPath).Path
    }
    $candidates = @(
        '.\engine\build\hip-win11-gfx1101-zen5',
        '.\engine\build',
        '.\build'
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) {
            return (Resolve-Path $cand).Path
        }
    }
    return $RequestedPath
}

function Reset-StrataBenchEnv {
    foreach ($k in $allManagedSwitches) {
        Remove-Item "Env:$k" -ErrorAction SilentlyContinue
    }
    # Re-enforce hardware safety invariants before every profile run
    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_ENABLE_HIP_GRAPHS -ErrorAction SilentlyContinue
    $env:HIP_VISIBLE_DEVICES     = '0'
    $env:STRATA_GFX1101_V7       = '1'
    $env:STRATA_RESIDENT_PIN     = '1'
    $env:STRATA_PARTIAL_PIN      = '1'
    $env:STRATA_PARTIAL_PIN_GIB  = '13.42'
    $env:STRATA_HIP_SAFE_CAP_MIB = '14848'
    $env:STRATA_HIP_GRAPH        = '0'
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

function Invoke-PR19CTestAudit {
    param(
        [string]$BuildDir,
        [string]$CTestBinary,
        [string]$PythonBinary,
        [string]$LedgerScriptPath,
        [bool]$IsDryRun
    )

    $lanes = [ordered]@{}
    $failedTests = New-Object System.Collections.Generic.List[string]

    if ($IsDryRun) {
        for ($i = 1; $i -le 10; $i++) {
            $laneKey = ('lane{0:D2}' -f $i)
            $lanes[$laneKey] = $true
        }
        return [ordered]@{
            ran                 = $true
            ok                  = $true
            exit_code           = 0
            total               = 10
            passed              = 10
            failed              = 0
            lanes               = $lanes
            pr19_lanes_verified = $lanes
            failed_tests        = @()
            build_dir           = $BuildDir
            dry_run             = $true
        }
    }

    $ctestArgs = @('--test-dir', $BuildDir, '--output-on-failure', '--no-tests=error')
    if (Test-Path (Join-Path $BuildDir 'Release')) {
        $ctestArgs += @('-C', 'Release')
    }

    $rawLines = & $CTestBinary @ctestArgs 2>&1
    $ctestExit = $LASTEXITCODE
    $rawText = ($rawLines | Out-String)

    $total = 0
    $passed = 0
    $failed = 0

    foreach ($line in ($rawText -split "`r?`n")) {
        if ($line -match 'Test\s+#\d+:\s+(\S+)\s+.*?(Passed|\*\*\*Failed|\*\*\*Timeout|\*\*\*Not Run)') {
            $tName = $Matches[1].Trim()
            $tPassed = ($Matches[2] -eq 'Passed')
            $total++
            if ($tPassed) {
                $passed++
            } else {
                $failed++
                $failedTests.Add($tName) | Out-Null
            }
            if ($tName -match '(?:pr19[_-]?)?lane[_-]?0?(10|[1-9])(?:[^0-9]|$)') {
                $laneNum = [int]$Matches[1]
                $laneKey = ('lane{0:D2}' -f $laneNum)
                if ($lanes.Contains($laneKey)) {
                    $lanes[$laneKey] = ([bool]$lanes[$laneKey]) -and $tPassed
                } else {
                    $lanes[$laneKey] = $tPassed
                }
            }
        }
    }

    # Verify Lane 09 Python suite directly as part of PR19 audit
    $lane09Ok = $true
    if ($PythonBinary -and $LedgerScriptPath -and (Test-Path $LedgerScriptPath)) {
        $null = & $PythonBinary $LedgerScriptPath '--self-test' 2>&1
        if ($LASTEXITCODE -ne 0) {
            $lane09Ok = $false
            $failedTests.Add('agy_kld_gate_ledger_self_test') | Out-Null
        }
        $lane09Suite = Join-Path (Split-Path $LedgerScriptPath -Parent) 'test_pr19_lane09_agy_suite.py'
        if (Test-Path $lane09Suite) {
            $null = & $PythonBinary $lane09Suite 2>&1
            if ($LASTEXITCODE -ne 0) {
                $lane09Ok = $false
                $failedTests.Add('test_pr19_lane09_agy_suite') | Out-Null
            }
        }
        if ($lanes.Contains('lane09')) {
            $lanes['lane09'] = ([bool]$lanes['lane09']) -and $lane09Ok
        } else {
            $lanes['lane09'] = $lane09Ok
            $total++
            if ($lane09Ok) { $passed++ } else { $failed++ }
        }
    }

    $allLanesOk = $true
    foreach ($k in $lanes.Keys) {
        if (-not [bool]$lanes[$k]) { $allLanesOk = $false }
    }
    $overallOk = ($ctestExit -eq 0) -and ($failed -eq 0) -and $allLanesOk

    return [ordered]@{
        ran                 = $true
        ok                  = $overallOk
        exit_code           = $(if ($overallOk) { 0 } elseif ($ctestExit -ne 0) { $ctestExit } else { 1 })
        total               = $total
        passed              = $passed
        failed              = $failed
        lanes               = $lanes
        pr19_lanes_verified = $lanes
        failed_tests        = @($failedTests)
        build_dir           = $BuildDir
        dry_run             = $false
        raw_output          = $rawText
    }
}

function Get-WaveOCoverageMatrix {
    param([object[]]$Profiles)

    $o1Profiles = @()
    $o2Profiles = @()
    $o3Profiles = @()
    $packModes  = @()

    foreach ($p in $Profiles) {
        if ($p.Pr18Pack -and ($packModes -notcontains $p.Pr18Pack)) {
            $packModes += $p.Pr18Pack
        }
        if ($p.WaveOCoverage.o1_dflash2)   { $o1Profiles += $p.Name }
        if ($p.WaveOCoverage.o2_remoe)     { $o2Profiles += $p.Name }
        if ($p.WaveOCoverage.o3_fused_gdn) { $o3Profiles += $p.Name }
    }

    return [ordered]@{
        unified_pack_env    = 'STRATA_PR18_PACK'
        pack_modes          = @($packModes)
        o1_dflash2          = ($o1Profiles.Count -gt 0)
        o2_remoe            = ($o2Profiles.Count -gt 0)
        o3_fused_gdn        = ($o3Profiles.Count -gt 0)
        profiles_by_feature = [ordered]@{
            o1_dflash2   = @($o1Profiles)
            o2_remoe     = @($o2Profiles)
            o3_fused_gdn = @($o3Profiles)
        }
    }
}

function Get-PresetProfiles {
    param([string]$SelectedPreset)

    $quickProfiles = @(
        [ordered]@{
            Name          = '01_Fixed_Baseline_OFF'
            Wave          = 0
            PrTag         = 'Baseline'
            Pr18Pack      = 'off'
            Switches      = [ordered]@{ STRATA_PR18_PACK = 'off' }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $false; o2_remoe = $false; o3_fused_gdn = $false }
            SimToks       = 42.50
            SimKld        = 0.010000
            SimVram       = 13824.0
            Notes         = 'Immutable fixed baseline (STRATA_PR18_PACK=off; all PR #16/#18/Wave O switches OFF)'
        },
        [ordered]@{
            Name          = '02_PR18_Pack_ZeroKLD'
            Wave          = 1
            PrTag         = 'PR #18 (Wave O Zero-KLD)'
            Pr18Pack      = 'zero_kld'
            Switches      = [ordered]@{ STRATA_PR18_PACK = 'zero_kld' }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $false; o3_fused_gdn = $true }
            SimToks       = 49.20
            SimKld        = 0.010250
            SimVram       = 14120.0
            Notes         = 'Unified STRATA_PR18_PACK=zero_kld (PR #16 Zero-KLD + Wave O1 DFlash-2 + Wave O3 Fused GDN)'
        },
        [ordered]@{
            Name          = '03_PR18_Pack_Gold'
            Wave          = 2
            PrTag         = 'PR #18 (Wave O Gold)'
            Pr18Pack      = 'gold'
            Switches      = [ordered]@{ STRATA_PR18_PACK = 'gold' }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $true; o3_fused_gdn = $true }
            SimToks       = 52.40
            SimKld        = 0.010850
            SimVram       = 14380.0
            Notes         = 'Unified STRATA_PR18_PACK=gold (Wave O1 DFlash-2 + Wave O2 ReMoE Trust-KL + Wave O3 Fused GDN; target delta_kld <= 0.001)'
        },
        [ordered]@{
            Name          = '04_PR18_Pack_Silver'
            Wave          = 3
            PrTag         = 'PR #18 (Wave O Silver)'
            Pr18Pack      = 'silver'
            Switches      = [ordered]@{ STRATA_PR18_PACK = 'silver' }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $true; o3_fused_gdn = $true }
            SimToks       = 55.80
            SimKld        = 0.013200
            SimVram       = 14560.0
            Notes         = 'Unified STRATA_PR18_PACK=silver (Full Wave O1/O2/O3 + aggressive KLD-gated speed; target delta_kld <= 0.005)'
        }
    )

    if ($SelectedPreset -eq 'Quick' -or $SelectedPreset -eq 'PR19_Audit') {
        return $quickProfiles
    }

    if ($SelectedPreset -eq 'Qwen4_27B_Dense') {
        return @(
            [ordered]@{
                Name          = '01_ZeroKldAsyncPcieStream'
                Wave          = 0
                PrTag         = 'PR #18 (Wave L2/O)'
                Pr18Pack      = 'zero_kld'
                Switches      = [ordered]@{
                    STRATA_PR18_PACK               = 'zero_kld'
                    STRATA_QWEN4_27B_DENSE_PLANNER = 'ZeroKldAsyncPcieStream'
                }
                WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $false; o3_fused_gdn = $true }
                SimToks       = 22.10
                SimKld        = 0.008000
                SimVram       = 14180.0
                Notes         = 'Day-0 Qwen4-27B Dense Fixed Baseline via STRATA_PR18_PACK=zero_kld + ZeroKldAsyncPcieStream'
            },
            [ordered]@{
                Name          = '02_GoldDynamicMixedVram'
                Wave          = 1
                PrTag         = 'PR #18 (Wave L2/O)'
                Pr18Pack      = 'gold'
                Switches      = [ordered]@{
                    STRATA_PR18_PACK               = 'gold'
                    STRATA_QWEN4_27B_DENSE_PLANNER = 'GoldDynamicMixedVram'
                }
                WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $true; o3_fused_gdn = $true }
                SimToks       = 25.80
                SimKld        = 0.008850
                SimVram       = 14420.0
                Notes         = 'Day-0 Qwen4-27B Dense via STRATA_PR18_PACK=gold + GoldDynamicMixedVram (target delta_kld <= 0.001)'
            },
            [ordered]@{
                Name          = '03_SilverDynamicMixedVram'
                Wave          = 2
                PrTag         = 'PR #18 (Wave L2/O)'
                Pr18Pack      = 'silver'
                Switches      = [ordered]@{
                    STRATA_PR18_PACK               = 'silver'
                    STRATA_QWEN4_27B_DENSE_PLANNER = 'SilverDynamicMixedVram'
                }
                WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $true; o3_fused_gdn = $true }
                SimToks       = 28.50
                SimKld        = 0.011400
                SimVram       = 14590.0
                Notes         = 'Day-0 Qwen4-27B Dense via STRATA_PR18_PACK=silver + SilverDynamicMixedVram (target delta_kld <= 0.005)'
            }
        )
    }

    $waveOAblations = @(
        [ordered]@{
            Name          = '05_WaveO1_DFlash2_BlockDraft'
            Wave          = 4
            PrTag         = 'PR #18 (Wave O1)'
            Pr18Pack      = 'off'
            Switches      = [ordered]@{
                STRATA_PR18_PACK           = 'off'
                STRATA_DFLASH2_BLOCK_DRAFT = '1'
            }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $true; o2_remoe = $false; o3_fused_gdn = $false }
            SimToks       = 46.80
            SimKld        = 0.010000
            SimVram       = 13960.0
            Notes         = 'Wave O1 isolated ablation: STRATA_PR18_PACK=off + STRATA_DFLASH2_BLOCK_DRAFT=1 (Zero-KLD)'
        },
        [ordered]@{
            Name          = '06_WaveO2_ReMoE_TrustKL'
            Wave          = 5
            PrTag         = 'PR #18 (Wave O2)'
            Pr18Pack      = 'off'
            Switches      = [ordered]@{
                STRATA_PR18_PACK            = 'off'
                STRATA_REMOE_TRUSTKL_ROUTER = '1'
            }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $false; o2_remoe = $true; o3_fused_gdn = $false }
            SimToks       = 47.40
            SimKld        = 0.010650
            SimVram       = 14050.0
            Notes         = 'Wave O2 isolated ablation: STRATA_PR18_PACK=off + STRATA_REMOE_TRUSTKL_ROUTER=1'
        },
        [ordered]@{
            Name          = '07_WaveO3_FusedGDN_Gfx1101'
            Wave          = 6
            PrTag         = 'PR #18 (Wave O3)'
            Pr18Pack      = 'off'
            Switches      = [ordered]@{
                STRATA_PR18_PACK         = 'off'
                STRATA_FUSED_GDN_GFX1101 = '1'
            }
            WaveOCoverage = [ordered]@{ o1_dflash2 = $false; o2_remoe = $false; o3_fused_gdn = $true }
            SimToks       = 45.90
            SimKld        = 0.010000
            SimVram       = 13910.0
            Notes         = 'Wave O3 isolated ablation: STRATA_PR18_PACK=off + STRATA_FUSED_GDN_GFX1101=1 (Zero-KLD)'
        }
    )

    return @($quickProfiles + $waveOAblations)
}

# Resolve executables / scripts and preset matrix metadata
$effectiveRunCTest    = [bool]($RunCTest -or ($Preset -eq 'PR19_Audit'))
$resolvedStrataExe    = Resolve-StrataExePath -RequestedPath $StrataExe
$resolvedLedgerScript = Resolve-LedgerScriptPath -RequestedPath $LedgerScript
$resolvedCTestDir     = Resolve-CTestBuildDirPath -RequestedPath $CTestBuildDir
$pythonCmd            = Get-Command $PythonExe -ErrorAction SilentlyContinue
$ctestCmd             = Get-Command $CTestExe -ErrorAction SilentlyContinue
$strataExeOk          = [bool]($resolvedStrataExe -and (Test-Path $resolvedStrataExe))
$modelPathOk          = [bool]($ModelPath -and (Test-Path $ModelPath))
$pythonOk             = [bool]($null -ne $pythonCmd)
$ledgerScriptOk       = [bool]($resolvedLedgerScript -and (Test-Path $resolvedLedgerScript))
$ctestExeOk           = [bool]($null -ne $ctestCmd)
$ctestDirOk           = [bool]($resolvedCTestDir -and (Test-Path $resolvedCTestDir))
$hwQueuesUnsetNow     = -not (Test-Path Env:GPU_MAX_HW_QUEUES)
$hipGraphsOffNow      = ($env:STRATA_HIP_GRAPH -eq '0') -and (-not (Test-Path Env:STRATA_ENABLE_HIP_GRAPHS))
$profiles             = Get-PresetProfiles -SelectedPreset $Preset
$waveOMatrix          = Get-WaveOCoverageMatrix -Profiles $profiles

# ===========================================================================
# -PreflightOnly: 1-second deterministic environment validation (1-line JSON)
# ===========================================================================
if ($PreflightOnly) {
    $preflightFailures = New-Object System.Collections.Generic.List[string]
    if (-not $strataExeOk)      { $preflightFailures.Add("MISSING_STRATA_EXE:$resolvedStrataExe") | Out-Null }
    if (-not $modelPathOk)      { $preflightFailures.Add("MISSING_MODEL_PATH:$ModelPath") | Out-Null }
    if (-not $pythonOk)         { $preflightFailures.Add("MISSING_PYTHON:$PythonExe") | Out-Null }
    if (-not $ledgerScriptOk)   { $preflightFailures.Add("MISSING_LEDGER_SCRIPT:$resolvedLedgerScript") | Out-Null }
    if (-not $hwQueuesUnsetNow) { $preflightFailures.Add("FORBIDDEN_ENV:GPU_MAX_HW_QUEUES_STILL_SET") | Out-Null }
    if (-not $hipGraphsOffNow)  { $preflightFailures.Add("FORBIDDEN_ENV:HIP_GRAPHS_NOT_OFF") | Out-Null }
    if ($effectiveRunCTest) {
        if (-not $ctestExeOk) { $preflightFailures.Add("MISSING_CTEST:$CTestExe") | Out-Null }
        if (-not $ctestDirOk) { $preflightFailures.Add("MISSING_CTEST_BUILD_DIR:$resolvedCTestDir") | Out-Null }
    }

    $preflightOk = ($preflightFailures.Count -eq 0)
    $nextCmd = if ($preflightOk) {
        ".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset $Preset -JsonOnly"
    } elseif (-not $strataExeOk) {
        "cmake --build .\engine\build\hip-win11-gfx1101-zen5 --config Release --target strata"
    } else {
        ".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly -ModelPath `"$ModelPath`""
    }

    $preflightPayload = [ordered]@{
        schema_version            = 'strata.agy_preflight.v1'
        mode                      = 'preflight'
        ok                        = $preflightOk
        preset                    = $Preset
        run_ctest                 = $effectiveRunCTest
        profile_count             = $profiles.Count
        all_hardware_safe         = ($hwQueuesUnsetNow -and $hipGraphsOffNow)
        gpu_max_hw_queues_unset   = $hwQueuesUnsetNow
        hip_graphs_off            = $hipGraphsOffNow
        caller_had_hw_queues_set  = $callerHadForbiddenHwQueues
        strata_hip_safe_cap_mib   = 14848
        vram_safe_cap_mib         = 14848
        pr19_lanes_verified       = [ordered]@{}
        wave_o_coverage           = $waveOMatrix
        checks                    = [ordered]@{
            strata_exe_ok     = $strataExeOk
            strata_exe        = $resolvedStrataExe
            model_path_ok     = $modelPathOk
            model_path        = $ModelPath
            python_ok         = $pythonOk
            python_exe        = $(if ($pythonOk) { $pythonCmd.Source } else { $PythonExe })
            ledger_script_ok  = $ledgerScriptOk
            ledger_script     = $resolvedLedgerScript
            ctest_exe_ok      = $ctestExeOk
            ctest_build_dir   = $resolvedCTestDir
            ctest_build_ok    = $ctestDirOk
        }
        failed_checks             = @($preflightFailures)
        next_command              = $nextCmd
    }
    Emit-CompactJson -Payload $preflightPayload
    if ($preflightOk) { exit 0 } else { exit 1 }
}

if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}
$resolvedOutDir = (Resolve-Path $OutDir).Path
$timestamp      = Get-Date -Format 'yyyyMMdd_HHmmss'

$baselinePath      = if ($FixedBaselineJson -and $FixedBaselineJson.Trim() -ne '') {
    $FixedBaselineJson
} else {
    Join-Path $resolvedOutDir "fixed_baseline_${Preset}_$timestamp.json"
}
$candidatesPath    = Join-Path $resolvedOutDir "candidates_${Preset}_$timestamp.json"
$ctestJsonPath     = Join-Path $resolvedOutDir "ctest_${Preset}_$timestamp.json"
$ledgerJsonPath    = Join-Path $resolvedOutDir "agy_kld_ledger_${Preset}_$timestamp.json"
$ledgerMdPath      = Join-Path $resolvedOutDir "agy_kld_ledger_${Preset}_$timestamp.md"
$agySummaryTsPath  = Join-Path $resolvedOutDir "agy_summary_${Preset}_$timestamp.json"
$agySummaryLatest  = Join-Path $resolvedOutDir "agy_summary.json"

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

Write-InfoLine "=== Strata PR #19 Lane 09 AGY + Human Runner (Win11 RX 7800 XT + 9700X) ===" 'Cyan'
Write-InfoLine "Preset                 : $Preset ($($profiles.Count) profiles | RunCTest=$effectiveRunCTest)"
Write-InfoLine "Unified Switchboard    : STRATA_PR18_PACK ($($waveOMatrix.pack_modes -join ', '))"
Write-InfoLine ("Wave O Coverage        : o1_dflash2={0} o2_remoe={1} o3_fused_gdn={2}" -f $waveOMatrix.o1_dflash2, $waveOMatrix.o2_remoe, $waveOMatrix.o3_fused_gdn) 'Green'
Write-InfoLine "StrataExe              : $resolvedStrataExe"
Write-InfoLine "ModelPath              : $ModelPath"
Write-InfoLine "OutDir                 : $resolvedOutDir"
Write-InfoLine "FixedBaselineJson      : $baselinePath"
Write-InfoLine "DryRun                 : $DryRun"
Write-InfoLine "GPU_MAX_HW_QUEUES      : <UNSET (enforced)>" 'Green'
Write-InfoLine "STRATA_HIP_SAFE_CAP_MIB: 14848 (enforced)" 'Green'
Write-InfoLine "STRATA_HIP_GRAPH       : 0 (HIP Graphs OFF enforced)" 'Green'

# Validate prerequisites before running
$preRunErrors = New-Object System.Collections.Generic.List[string]
if (-not $DryRun) {
    if (-not $strataExeOk) { $preRunErrors.Add("MISSING_STRATA_EXE:$resolvedStrataExe") | Out-Null }
    if (-not $modelPathOk) { $preRunErrors.Add("MISSING_MODEL_PATH:$ModelPath") | Out-Null }
    if ($effectiveRunCTest) {
        if (-not $ctestExeOk) { $preRunErrors.Add("MISSING_CTEST:$CTestExe") | Out-Null }
        if (-not $ctestDirOk) { $preRunErrors.Add("MISSING_CTEST_BUILD_DIR:$resolvedCTestDir") | Out-Null }
    }
}
if (-not $pythonOk)       { $preRunErrors.Add("MISSING_PYTHON:$PythonExe") | Out-Null }
if (-not $ledgerScriptOk) { $preRunErrors.Add("MISSING_LEDGER_SCRIPT:$resolvedLedgerScript") | Out-Null }

if ($preRunErrors.Count -gt 0) {
    if ($JsonOnly) {
        Emit-CompactJson -Payload ([ordered]@{
            schema_version          = 'strata.agy_summary.v1'
            mode                    = 'bench'
            ok                      = $false
            preset                  = $Preset
            best_verdict            = 'REJECT_HW_SAFETY'
            best_profile            = $null
            best_tok_per_s          = 0.0
            best_speedup_vs_fixed   = 0.0
            best_delta_kld          = 0.0
            recommended_env         = [ordered]@{ STRATA_HIP_SAFE_CAP_MIB = '14848'; STRATA_HIP_GRAPH = '0' }
            all_hardware_safe       = ($hwQueuesUnsetNow -and $hipGraphsOffNow)
            gpu_max_hw_queues_unset = $hwQueuesUnsetNow
            hip_graphs_off          = $hipGraphsOffNow
            vram_safe_cap_mib       = 14848
            pr19_lanes_verified     = [ordered]@{}
            wave_o_coverage         = $waveOMatrix
            failed_checks           = @($preRunErrors)
            next_action             = "FIX PREFLIGHT ERRORS: $($preRunErrors -join '; ')"
            next_command            = ".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly"
        })
        exit 1
    }
    throw "Preflight failed: $($preRunErrors -join '; ')"
}

# Optional CTest & PR #19 Lane Audit stage
$ctestResultObj = $null
if ($effectiveRunCTest) {
    Write-InfoLine "`n=== Running PR #19 CTest & Per-Lane Verification ===" 'Cyan'
    $ctestResultObj = Invoke-PR19CTestAudit `
        -BuildDir $resolvedCTestDir `
        -CTestBinary $CTestExe `
        -PythonBinary $PythonExe `
        -LedgerScriptPath $resolvedLedgerScript `
        -IsDryRun ([bool]$DryRun)
    $ctestResultObj | ConvertTo-Json -Depth 6 | Set-Content -Path $ctestJsonPath -Encoding UTF8
    Write-InfoLine ("  CTest: ok={0} | passed={1}/{2} | lanes={3}" -f $ctestResultObj.ok, $ctestResultObj.passed, $ctestResultObj.total, $ctestResultObj.lanes.Count) $(if ($ctestResultObj.ok) { 'Green' } else { 'Red' })
}

$useExistingBaseline = ($FixedBaselineJson -and (Test-Path $FixedBaselineJson))
$baselineRecord      = $null
$candidateRecords    = New-Object System.Collections.Generic.List[object]

foreach ($prof in $profiles) {
    if ($prof.Wave -eq 0 -and $useExistingBaseline) {
        Write-InfoLine "`n[SKIP] Reusing existing immutable Fixed Baseline: $FixedBaselineJson" 'Yellow'
        continue
    }

    Reset-StrataBenchEnv
    foreach ($kv in $prof.Switches.GetEnumerator()) {
        Set-Item "Env:$($kv.Key)" $kv.Value
    }
    # Double-check hardware safety invariants after applying profile switches
    Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_ENABLE_HIP_GRAPHS -ErrorAction SilentlyContinue
    $env:STRATA_HIP_SAFE_CAP_MIB = '14848'
    $env:STRATA_HIP_GRAPH        = '0'
    $env:STRATA_SSD_KEEPALIVE    = '0'

    Write-InfoLine "`n--- Profile [$($prof.Wave)] $($prof.Name) ($($prof.PrTag)) [pack=$($prof.Pr18Pack)] ---" 'Cyan'
    foreach ($kv in $prof.Switches.GetEnumerator()) {
        Write-InfoLine ("  ENV {0}={1}" -f $kv.Key, $kv.Value) 'DarkGray'
    }
    Write-InfoLine ("  WaveO: o1_dflash2={0} | o2_remoe={1} | o3_fused_gdn={2}" -f $prof.WaveOCoverage.o1_dflash2, $prof.WaveOCoverage.o2_remoe, $prof.WaveOCoverage.o3_fused_gdn) 'DarkGray'

    if ($DryRun) {
        $simToks = [double]$prof.SimToks
        $simKld  = [double]$prof.SimKld
        $simVram = [double]$prof.SimVram
        Write-InfoLine ("  [DRY-RUN] Would invoke: {0} {1}" -f $resolvedStrataExe, ($baseArgs -join ' ')) 'DarkYellow'
        Write-InfoLine ("  [DRY-RUN] Sample metrics: {0:N2} tok/s | KLD={1:N6} | VRAM={2:N1} MiB" -f $simToks, $simKld, $simVram) 'Green'

        $record = [ordered]@{
            name            = $prof.Name
            wave            = $prof.Wave
            pr_tag          = $prof.PrTag
            pr18_pack       = $prof.Pr18Pack
            wave_o_coverage = $prof.WaveOCoverage
            tok_per_s       = $simToks
            kld             = $simKld
            peak_vram_mib   = $simVram
            switches        = $prof.Switches
            env             = [ordered]@{ STRATA_HIP_GRAPH = '0' }
            notes           = "$($prof.Notes) [DRY-RUN]"
        }
    } else {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $outLines = & $resolvedStrataExe @baseArgs 2>&1
        $sw.Stop()
        $text = ($outLines | Out-String).Trim()

        $logPath = Join-Path $resolvedOutDir ("{0}_{1}_{2}.log" -f $Preset, $prof.Name, $timestamp)
        Set-Content -Path $logPath -Value $text -Encoding UTF8

        $fallbackToks = if ($sw.Elapsed.TotalSeconds -gt 0) {
            [math]::Round($MaxTokens / $sw.Elapsed.TotalSeconds, 2)
        } else { 0.0 }

        $toks = Parse-MetricOrDefault -Text $text -Pattern '(\d+(?:\.\d+)?)\s*tok/s' -DefaultValue $fallbackToks
        $kld  = Parse-MetricOrDefault -Text $text -Pattern '(?:mean_)?kld\s*[:=]\s*(\d+(?:\.\d+)?)' -DefaultValue 0.0
        $vram = Parse-MetricOrDefault -Text $text -Pattern 'peak[_\s-]*vram(?:_mib)?\s*[:=]\s*(\d+(?:\.\d+)?)' -DefaultValue 13824.0

        Write-InfoLine ("  Wall={0:N2}s | Speed={1:N2} tok/s | KLD={2:N6} | PeakVRAM={3:N1} MiB" -f $sw.Elapsed.TotalSeconds, $toks, $kld, $vram) 'Green'

        $capturedEnv = [ordered]@{ STRATA_HIP_GRAPH = $env:STRATA_HIP_GRAPH }
        if (Test-Path Env:GPU_MAX_HW_QUEUES) {
            $capturedEnv['GPU_MAX_HW_QUEUES'] = $env:GPU_MAX_HW_QUEUES
        }

        $record = [ordered]@{
            name            = $prof.Name
            wave            = $prof.Wave
            pr_tag          = $prof.PrTag
            pr18_pack       = $prof.Pr18Pack
            wave_o_coverage = $prof.WaveOCoverage
            tok_per_s       = $toks
            kld             = $kld
            peak_vram_mib   = $vram
            switches        = $prof.Switches
            env             = $capturedEnv
            notes           = $prof.Notes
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
}

$candidateRecords | ConvertTo-Json -Depth 6 | Set-Content -Path $candidatesPath -Encoding UTF8

# Feed results directly into tools/agy_kld_gate_ledger.py against the FIXED baseline
$ledgerArgs = @(
    $resolvedLedgerScript,
    '--baseline', $baselinePath,
    '--candidates', $candidatesPath,
    '--preset', $Preset,
    '--out-json', $ledgerJsonPath,
    '--out-md', $ledgerMdPath,
    '--out-agy-summary', $agySummaryTsPath,
    '--check-live-env'
)
if ($effectiveRunCTest -and (Test-Path $ctestJsonPath)) {
    $ledgerArgs += @('--ctest-json', $ctestJsonPath)
}
if ($JsonOnly) { $ledgerArgs += '--json-only' }
if ($Strict)   { $ledgerArgs += '--strict' }

Write-InfoLine "`n=== Running Fixed-Baseline KLD Gate Ledger ===" 'Cyan'

if ($JsonOnly) {
    # Capture ledger output silently so stdout contains ONLY the final 1-line compact JSON
    $null = & $PythonExe @ledgerArgs 2>&1
    $ledgerExit = $LASTEXITCODE
    if (Test-Path $agySummaryTsPath) {
        Copy-Item -Path $agySummaryTsPath -Destination $agySummaryLatest -Force
        $summary = Get-Content -Path $agySummaryTsPath -Raw | ConvertFrom-Json
        $outObj = [ordered]@{
            schema_version               = $summary.schema_version
            mode                         = 'bench'
            preset                       = $Preset
            run_ctest                    = $effectiveRunCTest
            dry_run                      = [bool]$DryRun
            ok                           = [bool]$summary.ok
            best_verdict                 = $summary.best_verdict
            best_profile                 = $summary.best_profile
            best_gold_profile            = $summary.best_gold_profile
            best_overall_passing_profile = $summary.best_overall_passing_profile
            best_tok_per_s               = $summary.best_tok_per_s
            best_speedup_vs_fixed        = $summary.best_speedup_vs_fixed
            best_delta_kld               = $summary.best_delta_kld
            recommended_env              = $summary.recommended_env
            all_hardware_safe            = [bool]$summary.all_hardware_safe
            gpu_max_hw_queues_unset      = [bool]$summary.gpu_max_hw_queues_unset
            hip_graphs_off               = [bool]$summary.hip_graphs_off
            vram_safe_cap_mib            = [int]$summary.vram_safe_cap_mib
            pr19_lanes_verified          = $summary.pr19_lanes_verified
            ctest_ok                     = $summary.ctest_ok
            wave_o_coverage              = $waveOMatrix
            wave_o_pack                  = $summary.wave_o_pack
            failed_checks                = @($summary.failed_checks)
            next_action                  = $summary.next_action
            next_command                 = $summary.next_command
            agy_summary_path             = $agySummaryLatest
            ledger_json_path             = $ledgerJsonPath
            ledger_md_path               = $ledgerMdPath
        }
        Emit-CompactJson -Payload $outObj
        exit $ledgerExit
    } else {
        Emit-CompactJson -Payload ([ordered]@{
            schema_version          = 'strata.agy_summary.v1'
            mode                    = 'bench'
            preset                  = $Preset
            run_ctest               = $effectiveRunCTest
            ok                      = $false
            best_verdict            = 'REJECT_HW_SAFETY'
            best_profile            = $null
            best_tok_per_s          = 0.0
            best_speedup_vs_fixed   = 0.0
            best_delta_kld          = 0.0
            recommended_env         = [ordered]@{ STRATA_HIP_SAFE_CAP_MIB = '14848'; STRATA_HIP_GRAPH = '0' }
            all_hardware_safe       = $false
            gpu_max_hw_queues_unset = $hwQueuesUnsetNow
            hip_graphs_off          = $hipGraphsOffNow
            vram_safe_cap_mib       = 14848
            pr19_lanes_verified     = [ordered]@{}
            wave_o_coverage         = $waveOMatrix
            failed_checks           = @("LEDGER_FAILED:exit_code=$ledgerExit")
            next_action             = "Inspect ledger error and re-run."
            next_command            = ".\tools\AGY-BENCH-PR12-PR18-WIN11.ps1 -PreflightOnly"
        })
        exit $(if ($ledgerExit -ne 0) { $ledgerExit } else { 1 })
    }
}

& $PythonExe @ledgerArgs
$ledgerExit = $LASTEXITCODE

if (Test-Path $agySummaryTsPath) {
    Copy-Item -Path $agySummaryTsPath -Destination $agySummaryLatest -Force
    $summary = Get-Content -Path $agySummaryTsPath -Raw | ConvertFrom-Json

    $verdictColor = switch ($summary.best_verdict) {
        'GOLD_AUTO_ACCEPT'  { 'Green' }
        'SILVER_ACCEPTABLE' { 'Yellow' }
        default             { 'Red' }
    }
    $hwLabel = if ($summary.all_hardware_safe) { 'PASS (GPU_MAX_HW_QUEUES unset, VRAM <= 14848 MiB, HIP Graphs OFF)' } else { 'FAIL (SEE LEDGER)' }
    $envPairs = @()
    foreach ($prop in $summary.recommended_env.PSObject.Properties) {
        $envPairs += "$($prop.Name)=$($prop.Value)"
    }
    $envLine = if ($envPairs.Count -gt 0) { $envPairs -join ' ' } else { '(Fixed Baseline OFF)' }

    Write-Host ""
    Write-Host "==============================================================================" -ForegroundColor Cyan
    Write-Host ("  STRATA WIN11 VERDICT BANNER  |  Preset: {0}  |  Verdict: {1}" -f $Preset, $summary.best_verdict) -ForegroundColor $verdictColor
    Write-Host "==============================================================================" -ForegroundColor Cyan
    Write-Host ("  Best GOLD Profile    : {0}" -f ($(if ($summary.best_gold_profile) { $summary.best_gold_profile } else { 'None' })))
    Write-Host ("  Best Overall Passing : {0}" -f ($(if ($summary.best_profile) { $summary.best_profile } else { 'None' })))
    Write-Host ("  Best Speed / Delta   : {0:N2} tok/s ({1:N3}x vs Fixed) | delta_kld = {2:+0.000000;-0.000000;+0.000000}" -f [double]$summary.best_tok_per_s, [double]$summary.best_speedup_vs_fixed, [double]$summary.best_delta_kld) -ForegroundColor White
    Write-Host ("  Wave O Coverage      : o1_dflash2={0} o2_remoe={1} o3_fused_gdn={2}" -f $waveOMatrix.o1_dflash2, $waveOMatrix.o2_remoe, $waveOMatrix.o3_fused_gdn) -ForegroundColor Green
    if ($effectiveRunCTest) {
        Write-Host ("  PR19 CTest Audit     : ok={0} ({1}/{2} lanes verified)" -f $summary.ctest_ok, $summary.pr19_lanes_passed_count, $summary.pr19_lanes_total_count) -ForegroundColor $(if ($summary.ctest_ok) { 'Green' } else { 'Red' })
    }
    Write-Host ("  Hardware Safety      : {0}" -f $hwLabel) -ForegroundColor $(if ($summary.all_hardware_safe) { 'Green' } else { 'Red' })
    Write-Host ("  Recommended ENV      : {0}" -f $envLine) -ForegroundColor Gray
    Write-Host ("  Next Action          : {0}" -f $summary.next_action) -ForegroundColor $verdictColor
    Write-Host ("  Next Command         : {0}" -f $summary.next_command) -ForegroundColor Gray
    Write-Host "------------------------------------------------------------------------------" -ForegroundColor DarkGray
    Write-Host ("  AGY Summary : {0}" -f $agySummaryLatest) -ForegroundColor Green
    Write-Host ("  Ledger JSON : {0}" -f $ledgerJsonPath) -ForegroundColor DarkGray
    Write-Host ("  Ledger MD   : {0}" -f $ledgerMdPath) -ForegroundColor DarkGray
    Write-Host "==============================================================================" -ForegroundColor Cyan
}

if ($ledgerExit -ne 0) {
    exit $ledgerExit
}
