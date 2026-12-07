#Requires -Version 5.1
<#
.SYNOPSIS
    RX 7800 XT (gfx1101, Win11 / ROCm 10.2, 32 GB RAM) Launch & Benchmark Script
    for ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS).
.DESCRIPTION
    - Enforces RX 7800 XT Win11 safety invariants (GPU_MAX_HW_QUEUES unset, HIP Graph OFF,
      Safe Cap 14848 MiB, WDDM Margin 1024 MiB, Prefill CPU Share 0, Linux-only
      STRATA_LINUX_PLE_MLOCK unset, Win11 STRATA_ZEN5_6WORKERS behavior untouched).
    - Keeps model weights strictly 0-SSD (STRATA_ARENA_RAM_FALLBACK=0) and prevents
      Windows ERROR_WORKING_SET_QUOTA (1453) via STRATA_PLE_AUTO_RAM=0.
    - Supports opt-in A/B presets for Wave N2/O/P and safe Wave S/T flags
      (STRATA_QWEN4_SUBWARP, STRATA_QWEN4_DRAFT_HEAD2, STRATA_GDN_STATE_VEC2,
      STRATA_TOPK_MULTI, STRATA_SCORES_DX, STRATA_KV_GROW_HOLD) plus Win11Full.
    - Benchmarks Q5_1 (15.36 GB, Gold +0.0006 KLD) vs Q8_0 (21.76 GB, 0.0000 KLD)
      and runs deterministic logit dumps for Fixed-Baseline KLD gating against base_w9.
#>
[CmdletBinding()]
param(
    [string]$StrataGenExe  = 'K:\Strata\build-gfx1101-verify\Release\strata_generate.exe',
    [string]$ModelShard1   = 'D:\Models\Qwen4-35B-A3B-GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
    [string]$PleQ51Path    = 'D:\Models\Qwen4-35B-A3B-GSQ-RCO\ngram\Qwen4-35B-A3B-engram-Q5_1.gguf_file',
    [string]$PleQ80Path    = 'D:\Models\Qwen4-35B-A3B-GSQ-RCO\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf',
    [string]$MtpPackedPath = '',
    [string]$NativeHeadGguf= '',
    [string]$FixedBaseDir  = 'K:\Strata\bench-results\opt_sweep_phase2\base_w9',
    [string]$OutDir        = 'K:\Strata\bench-results\gsq_rco_iq3xxs_m4',
    [ValidateSet('Q5_1','Q8_0','Both')]
    [string]$PleMode       = 'Both',
    [ValidateSet('Baseline','WaveN2','WaveO','WaveP','WaveNOP','WaveS','WaveT','WaveST','Win11Full','ABMatrix')]
    [string[]]$Preset      = @('Baseline'),
    [int]$MaxCtx           = 32768,
    [int]$GenTokens        = 256,
    [int]$SpecWindow       = 3,
    [switch]$UseFullRamPle,
    [switch]$SkipKldDump,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# --- 1. Hard RX 7800 XT Win11 ROCm 10.2 Safety Invariants ---
Remove-Item Env:GPU_MAX_HW_QUEUES      -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_LINUX_PLE_MLOCK -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES       = '0'
$env:STRATA_HIP_GRAPH          = '0'
$env:STRATA_HIP_SAFE_CAP_MIB   = '14848'
$env:STRATA_WDDM_MARGIN_MIB    = '1024'
$env:STRATA_PREFILL_CPU_SHARE  = '0'

# --- 2. Adopted Step 17 + Wave L Verified Opt-In Flags (Zero-KLD) ---
$env:STRATA_WMMA_SPLITK_HINTS  = '1'
$env:STRATA_IQ3S_MT1           = '1'
$env:STRATA_WIN32_PVM_BLOB     = '1'
$env:STRATA_PF_KQ_OCC          = '1'
$env:STRATA_DP4A_K_USE_DSY     = '1'
$env:STRATA_Q8_WAVE            = '1'
$env:STRATA_ATTN_RDNA3_DPP     = '1'
$env:STRATA_AVG_BLOB_SIZING    = '1'
$env:STRATA_KV_GROW_COLD_VICTIM= '1'
$env:STRATA_SHADOW_SAM         = '1'
$env:STRATA_ZEN5_PHYS_CAP      = '1'

# --- 3. 32 GB RAM + 0-SSD Weight Invariants ---
$env:STRATA_PLE_AUTO_RAM       = '0'   # Never VirtualLock PLE on 32 GB Win11 (avoids error 1453)
$env:STRATA_ARENA_RAM_FALLBACK = '0'   # Forbid silent fallback to --mmap-experts for model weights
$env:STRATA_SSD_KEEPALIVE      = '0'   # No idle NVMe keepalive reads

# Wave N2 + Wave O + Wave P + Wave S/T opt-in A/B matrix env flags (all OFF in Baseline)
$optInWaveVars = @(
    'STRATA_EXP8_DYN_LDS_NT',
    'STRATA_RDNA_Q6K_V2',
    'STRATA_I8_IQ_DOWN',
    'STRATA_NATIVE_ROUTER_256',
    'STRATA_PLE_Q5_1_SIMD',
    'STRATA_HOST_EXPERT_SPILLOVER_ONLY',
    'STRATA_WDDM_ANTI_SAWTOOTH',
    'STRATA_QWEN4_SUBWARP',
    'STRATA_QWEN4_DRAFT_HEAD2',
    'STRATA_GDN_STATE_VEC2',
    'STRATA_TOPK_MULTI',
    'STRATA_SCORES_DX',
    'STRATA_KV_GROW_HOLD'
)

# Keep experimental / non-zero-KLD, Linux-only, and opt-in wave switches strictly OFF by default
foreach ($v in @(
    'STRATA_PLE_RAM_NOPIN', 'STRATA_STRICT_ZERO_SSD', 'STRATA_PLE_CP2_PATH',
    'STRATA_COLD_DYNAMIC_TOPK', 'STRATA_PF_HC_FUSE', 'STRATA_RDNA3_BF16_FA',
    'STRATA_LINUX_PLE_MLOCK'
) + $optInWaveVars) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

function Invoke-GsqArm {
    param(
        [string]$ArmName,
        [string]$PresetName = 'Baseline',
        [string]$PlePath,
        [int]$RowCacheRows,
        [bool]$RamNoPin,
        [hashtable]$ExtraEnv = @{},
        [string]$HeadGgufPath = '',
        [string]$PromptText,
        [string]$DumpLogitsPath = ''
    )

    foreach ($v in $optInWaveVars) {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
    foreach ($k in $ExtraEnv.Keys) {
        Set-Item -Path "Env:$k" -Value ([string]$ExtraEnv[$k])
    }

    # Re-assert hard Win11 WDDM invariants & Linux-only exclusions after preset env (cannot be overridden)
    Remove-Item Env:GPU_MAX_HW_QUEUES      -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_LINUX_PLE_MLOCK -ErrorAction SilentlyContinue
    $env:STRATA_HIP_GRAPH         = '0'
    $env:STRATA_HIP_SAFE_CAP_MIB  = '14848'
    $env:STRATA_WDDM_MARGIN_MIB   = '1024'
    $env:STRATA_PREFILL_CPU_SHARE = '0'

    Remove-Item Env:STRATA_PLE_RAM_NOPIN   -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_STRICT_ZERO_SSD -ErrorAction SilentlyContinue
    if ($RamNoPin) {
        $env:STRATA_PLE_RAM_NOPIN   = '1'
        $env:STRATA_STRICT_ZERO_SSD = '1'
    }

    $argsList = @(
        '--native',         $ModelShard1,
        '--ple-gguf',       $PlePath,
        '--ple-io',         'direct',
        '--ple-row-cache',  "$RowCacheRows",
        '--ple-inflight',   '256',
        '--kv',             'int8',
        '--kv-grow',
        '--expert-cache',   'auto',
        '--expert-cache-per-layer',
        '--vram-reserve-mib', '1024',
        '--max-context',    "$MaxCtx",
        '--stage-timing'
    )

    if (-not [string]::IsNullOrWhiteSpace($MtpPackedPath)) {
        $argsList += @('--mtp', $MtpPackedPath, '--spec', "$SpecWindow")
    }

    if (-not [string]::IsNullOrWhiteSpace($HeadGgufPath)) {
        $argsList += @('--stream-token', '--native-head-gguf', $HeadGgufPath)
    }

    if (-not [string]::IsNullOrWhiteSpace($DumpLogitsPath)) {
        $argsList += @('--max-new', '1', '--greedy', '--dump-logits', $DumpLogitsPath, '--prompt', $PromptText)
    } else {
        $argsList += @('--max-new', "$GenTokens", '--greedy', '--prompt', $PromptText)
    }

    $logFile = Join-Path $OutDir "$ArmName.log"
    Write-Host "`n=== [GSQ-RCO IQ3_XXS] Arm: $ArmName (Preset: $PresetName) ===" -ForegroundColor Cyan
    Write-Host "  PLE: $PlePath (row_cache=$RowCacheRows, ram_nopin=$RamNoPin)" -ForegroundColor Gray
    if ($ExtraEnv.Count -gt 0) {
        $envPairs = ($ExtraEnv.Keys | Sort-Object | ForEach-Object { "$_=$($ExtraEnv[$_])" }) -join ' '
        Write-Host "  Opt-In Env: $envPairs" -ForegroundColor Gray
    }

    if ($DryRun) {
        Write-Host "  DRYRUN: $StrataGenExe $($argsList -join ' ')" -ForegroundColor Yellow
        return [pscustomobject]@{ arm=$ArmName; status='DRYRUN'; exit_code=0; log=$logFile }
    }
    if (-not (Test-Path $StrataGenExe)) { throw "Missing executable: $StrataGenExe" }
    if (-not (Test-Path $ModelShard1))  { throw "Missing GSQ-RCO IQ3_XXS shard 1: $ModelShard1" }
    if (-not (Test-Path $PlePath))      { throw "Missing PLE table: $PlePath" }

    & $StrataGenExe @argsList 2>&1 | Tee-Object -FilePath $logFile
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Warning "Arm $ArmName exited with code $code (see $logFile)"
    }
    return [pscustomobject]@{ arm=$ArmName; status=$(if ($code -eq 0) {'OK'} else {'FAIL'}); exit_code=$code; log=$logFile }
}

$promptJa   = '日本語でAMD RDNA3アーキテクチャのWave32と64MiB Infinity CacheがLLM推論のメモリ帯域ボトルネックに与える影響を技術的に詳しく解説してください。'
$promptCode = 'Write a high-performance C++17 lock-free single-producer single-consumer ring buffer with 64-byte cache-line alignment and unit tests.'

$targets = @()
if ($PleMode -eq 'Q5_1' -or $PleMode -eq 'Both') {
    $targets += @{ Tag = 'ple_q5_1'; Path = $PleQ51Path; Cache = 4194304; NoPin = [bool]$UseFullRamPle }
}
if ($PleMode -eq 'Q8_0' -or $PleMode -eq 'Both') {
    $targets += @{ Tag = 'ple_q8_0'; Path = $PleQ80Path; Cache = 2097152; NoPin = $false }
}

$presetDefs = @{
    Baseline  = @{ Env = @{}; UseNativeHead = $false }
    WaveN2    = @{ Env = @{ STRATA_PLE_Q5_1_SIMD = '1'; STRATA_HOST_EXPERT_SPILLOVER_ONLY = '1' }; UseNativeHead = $false }
    WaveO     = @{ Env = @{ STRATA_EXP8_DYN_LDS_NT = '1'; STRATA_RDNA_Q6K_V2 = '1'; STRATA_I8_IQ_DOWN = '1'; STRATA_NATIVE_ROUTER_256 = '1' }; UseNativeHead = $false }
    WaveP     = @{ Env = @{ STRATA_WDDM_ANTI_SAWTOOTH = '1' }; UseNativeHead = $true }
    WaveNOP   = @{ Env = @{ STRATA_PLE_Q5_1_SIMD = '1'; STRATA_HOST_EXPERT_SPILLOVER_ONLY = '1'; STRATA_EXP8_DYN_LDS_NT = '1'; STRATA_RDNA_Q6K_V2 = '1'; STRATA_I8_IQ_DOWN = '1'; STRATA_NATIVE_ROUTER_256 = '1'; STRATA_WDDM_ANTI_SAWTOOTH = '1' }; UseNativeHead = $true }
    WaveS     = @{ Env = @{ STRATA_QWEN4_SUBWARP = '1'; STRATA_QWEN4_DRAFT_HEAD2 = '1' }; UseNativeHead = $false }
    WaveT     = @{ Env = @{ STRATA_GDN_STATE_VEC2 = '1'; STRATA_TOPK_MULTI = '1'; STRATA_SCORES_DX = '1'; STRATA_KV_GROW_HOLD = '1' }; UseNativeHead = $false }
    WaveST    = @{ Env = @{ STRATA_QWEN4_SUBWARP = '1'; STRATA_QWEN4_DRAFT_HEAD2 = '1'; STRATA_GDN_STATE_VEC2 = '1'; STRATA_TOPK_MULTI = '1'; STRATA_SCORES_DX = '1'; STRATA_KV_GROW_HOLD = '1' }; UseNativeHead = $false }
    Win11Full = @{ Env = @{ STRATA_PLE_Q5_1_SIMD = '1'; STRATA_HOST_EXPERT_SPILLOVER_ONLY = '1'; STRATA_EXP8_DYN_LDS_NT = '1'; STRATA_RDNA_Q6K_V2 = '1'; STRATA_I8_IQ_DOWN = '1'; STRATA_NATIVE_ROUTER_256 = '1'; STRATA_WDDM_ANTI_SAWTOOTH = '1'; STRATA_QWEN4_SUBWARP = '1'; STRATA_QWEN4_DRAFT_HEAD2 = '1'; STRATA_GDN_STATE_VEC2 = '1'; STRATA_TOPK_MULTI = '1'; STRATA_SCORES_DX = '1'; STRATA_KV_GROW_HOLD = '1' }; UseNativeHead = $true }
}
$activePresets = if ($Preset -contains 'ABMatrix') { @('Baseline', 'WaveN2', 'WaveO', 'WaveP', 'WaveNOP', 'WaveS', 'WaveT', 'WaveST', 'Win11Full') } else { $Preset }

$summary = @()
foreach ($pName in $activePresets) {
    $pDef = $presetDefs[$pName]
    $headPath = if ($pDef.UseNativeHead) { $NativeHeadGguf } else { '' }
    foreach ($t in $targets) {
        $prefix = if ($pName -eq 'Baseline') { $t.Tag } else { "$($t.Tag)_$($pName.ToLowerInvariant())" }
        $summary += Invoke-GsqArm -ArmName "${prefix}_ja"   -PresetName $pName -PlePath $t.Path -RowCacheRows $t.Cache -RamNoPin $t.NoPin -ExtraEnv $pDef.Env -HeadGgufPath $headPath -PromptText $promptJa
        $summary += Invoke-GsqArm -ArmName "${prefix}_code" -PresetName $pName -PlePath $t.Path -RowCacheRows $t.Cache -RamNoPin $t.NoPin -ExtraEnv $pDef.Env -HeadGgufPath $headPath -PromptText $promptCode

        if (-not $SkipKldDump) {
            $logitsOut = Join-Path $OutDir "${prefix}_logits.bin"
            $summary += Invoke-GsqArm -ArmName "${prefix}_kld_dump" -PresetName $pName -PlePath $t.Path -RowCacheRows $t.Cache -RamNoPin $t.NoPin -ExtraEnv $pDef.Env -HeadGgufPath $headPath -PromptText $promptJa -DumpLogitsPath $logitsOut
        }
    }
}

if (-not $DryRun) {
    $summaryPath = Join-Path $OutDir 'gsq_rco_iq3xxs_summary.json'
    $summary | ConvertTo-Json -Depth 4 | Set-Content -Path $summaryPath -Encoding UTF8
    Write-Host "`n[GSQ-RCO IQ3_XXS] Summary written to $summaryPath" -ForegroundColor Green
}

Write-Host "[KLD Gate] Compare dumped logits against Fixed Baseline: $FixedBaseDir (Gold <= 0.001, Silver <= 0.005; never rebase)." -ForegroundColor Yellow
