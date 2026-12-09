#Requires -Version 5.1
<#
.SYNOPSIS
    One-click Windows 11 launcher presets for Qwen4-35B-A3B on single RX 7800 XT (gfx1101, 14.50 GiB Safe HIP Cap)
    + 32 GB DDR5-5600 (0-SSD RAM PLE-CP2 & 1M Context Safe Operation).
.DESCRIPTION
    Implements PR #14 Package E2 Windows 11 launch presets with strict hardware invariants:
      - Single RX 7800 XT (gfx1101, stock clocks / no OC, Safe HIP Cap = 14848 MiB = 14.50 GiB)
      - 32 GB DDR5-5600 (non-pinned RAM PLE-CP2 to respect WDDM pinning limits)
      - GPU_MAX_HW_QUEUES is ALWAYS UNSET before launch (Remove-Item Env:GPU_MAX_HW_QUEUES)
      - All PR #14 features are opt-in (cleared before applying the selected preset)

    Presets (-Preset):
      1. ud-iq4xs-0ssd        : GGUF UD-IQ4_XS + PLE-CP2 (0-SSD RAM resident) + SAM Cascade + DFlash2-Q4
      2. strata-balanced-0ssd : strata-q4-lite.exe + .strata Balanced + PLE-CP2 (max weight accuracy, 0-SSD)
      3. 1m-context-safe      : 1M context safe run (--native-rope, Safe HIP Cap 14848 MiB, WDDM pin-safe)
      4. max-quality-server   : strata serve + GDN Decay Scaling (opt-in) + TT-RSI / Best-of-N server launch
.EXAMPLE
    .\tools\LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -Preset ud-iq4xs-0ssd -DryRun
    .\tools\LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -Preset strata-balanced-0ssd -DryRun
    .\tools\LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -Preset 1m-context-safe -EnableTurboQuant -DryRun
    .\tools\LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1 -Preset max-quality-server -Port 8080 -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet('ud-iq4xs-0ssd', 'strata-balanced-0ssd', '1m-context-safe', 'max-quality-server')]
    [string]$Preset = 'ud-iq4xs-0ssd',

    [string]$Binary = '',
    [string]$Model = '',
    [string]$PleCp2Path = 'K:\Qwen4-35B-A3B\ple_qwen4_35b_cp2.ple2',
    [string]$DFlash2Pack = 'K:\Qwen4-35B-A3B\dflash2-qwen4-q4.pack',
    [string]$DraftVocab = 'K:\Qwen4-35B-A3B\draft_vocab_qwen4_full.bin',
    [string]$BindHost = '127.0.0.1',
    [int]$Port = 8080,

    [switch]$EnableTurboQuant,
    [switch]$DryRun,
    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot

# -----------------------------------------------------------------------------
# Strict RX 7800 XT (gfx1101) Invariant: ALWAYS UNSET GPU_MAX_HW_QUEUES
# (GPU_MAX_HW_QUEUES=1 causes -38% 16K prefill; =6 causes TheRock #9306 hangs)
# -----------------------------------------------------------------------------
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue

# Clear all opt-in PR #14 / PR #11 / Wave 25 variables first (strict default-OFF baseline)
$optInVars = @(
    'STRATA_HIP_SAFE_CAP_MIB',
    'STRATA_PLE_CP2_PATH',
    'STRATA_PLE_RAM_NOPIN',
    'STRATA_SAM_CASCADE',
    'STRATA_ADAPTIVE_SPEC_LEN',
    'STRATA_NATIVE_ROPE_AUTO',
    'STRATA_QSA_INDEXER_INT8',
    'STRATA_KV_1M_PLANNER',
    'STRATA_TURBOQUANT_KV',
    'STRATA_WDDM_VRAM_SUPERVISOR',
    'STRATA_WDDM_MAX_PIN_MIB',
    'STRATA_GDN_DECAY_SCALE',
    'STRATA_THINK_HESITATION_PENALTY',
    'STRATA_THINK_DEFAULT_BUDGET'
)
foreach ($v in $optInVars) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}

# Common verified single-RX-7800-XT (gfx1101, stock clocks, 14.50 GiB Safe HIP Cap) environment
$envMap = [ordered]@{
    'HIP_VISIBLE_DEVICES'      = '0'
    'STRATA_HIP_SAFE_CAP_MIB'  = '14848'  # 14.50 GiB Safe HIP Cap (single RX 7800 XT gfx1101)
    'GPU_STREAMOPS_CP_WAIT'    = '1'
    'HSA_ENABLE_SDMA_GPU_POLL' = '1'
    'PAL_ALWAYS_RESIDENT'      = '1'
    'HIP_FORCE_DEV_KERNARG'    = '1'
    'HSA_ENABLE_MWAITX'        = '0'
}

$resolvedBinary = $Binary
$resolvedModel  = $Model
$cliArgs        = @()

switch ($Preset) {
    'ud-iq4xs-0ssd' {
        # (1) GGUF UD-IQ4_XS + PLE-CP2 (0-SSD RAM resident) + SAM Cascade + DFlash2-Q4
        if ([string]::IsNullOrWhiteSpace($resolvedBinary)) {
            $resolvedBinary = Join-Path $RepoRoot 'build\Release\strata.exe'
        }
        if ([string]::IsNullOrWhiteSpace($resolvedModel)) {
            $resolvedModel = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-IQ4_XS.gguf'
        }
        $envMap['STRATA_PLE_CP2_PATH']      = $PleCp2Path
        $envMap['STRATA_PLE_RAM_NOPIN']     = '1'  # Non-pinned RAM residency (0 B SSD I/O)
        $envMap['STRATA_SAM_CASCADE']       = '1'
        $envMap['STRATA_ADAPTIVE_SPEC_LEN'] = '1'

        $cliArgs = @(
            'generate',
            '--model', $resolvedModel,
            '--max-context', '262144',
            '--prefill', '8192',
            '--kv', 'int8',
            '--spec', '6',
            '--draft', 'dflash2',
            '--draft-model', $DFlash2Pack,
            '--mtp-draft-vocab', $DraftVocab,
            '--draft-tap', 'block-input'
        )
    }

    'strata-balanced-0ssd' {
        # (2) strata-q4-lite.exe + .strata Balanced + PLE-CP2 (highest weight accuracy, 0-SSD)
        if ([string]::IsNullOrWhiteSpace($resolvedBinary)) {
            $resolvedBinary = Join-Path $RepoRoot 'build\Release\strata-q4-lite.exe'
        }
        if ([string]::IsNullOrWhiteSpace($resolvedModel)) {
            $resolvedModel = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-Balanced.strata'
        }
        $envMap['STRATA_PLE_CP2_PATH']         = $PleCp2Path
        $envMap['STRATA_PLE_RAM_NOPIN']        = '1'  # Non-pinned RAM residency (0 B SSD I/O)
        $envMap['STRATA_WDDM_VRAM_SUPERVISOR'] = '1'

        $cliArgs = @(
            'generate',
            '--pack', $resolvedModel,
            '--max-context', '131072',
            '--prefill', '8192',
            '--kv', 'int8',
            '--spec', '3'
        )
    }

    '1m-context-safe' {
        # (3) 1M context safe operation (--native-rope, Safe HIP Cap 14848 MiB, WDDM pin limit aware)
        if ([string]::IsNullOrWhiteSpace($resolvedBinary)) {
            $resolvedBinary = Join-Path $RepoRoot 'build\Release\strata.exe'
        }
        if ([string]::IsNullOrWhiteSpace($resolvedModel)) {
            $resolvedModel = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-IQ4_XS.gguf'
        }
        $envMap['STRATA_NATIVE_ROPE_AUTO']     = '1'  # Saves ~256 MiB RoPE table at 1M context
        $envMap['STRATA_KV_1M_PLANNER']        = '1'
        $envMap['STRATA_QSA_INDEXER_INT8']     = '1'
        $envMap['STRATA_WDDM_VRAM_SUPERVISOR'] = '1'
        $envMap['STRATA_WDDM_MAX_PIN_MIB']     = '12288'  # Stay safely under Windows 11 32 GB WDDM pin ceiling
        $envMap['STRATA_PLE_CP2_PATH']         = $PleCp2Path
        $envMap['STRATA_PLE_RAM_NOPIN']        = '1'      # Avoid pinning PLE table against WDDM quota
        if ($EnableTurboQuant) {
            $envMap['STRATA_TURBOQUANT_KV']    = '1'      # Opt-in 3.5-bit TurboQuant (~4.49 GiB @ 1M)
        }

        $cliArgs = @(
            'generate',
            '--model', $resolvedModel,
            '--max-context', '1048576',
            '--prefill', '4096',
            '--kv', 'k8v4',
            '--native-rope'
        )
    }

    'max-quality-server' {
        # (4) strata serve + GDN Decay Scaling (opt-in) + TT-RSI / Best-of-N server launch
        if ([string]::IsNullOrWhiteSpace($resolvedBinary)) {
            $resolvedBinary = Join-Path $RepoRoot 'build\Release\strata.exe'
        }
        if ([string]::IsNullOrWhiteSpace($resolvedModel)) {
            $resolvedModel = 'K:\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-IQ4_XS.gguf'
        }
        $envMap['STRATA_GDN_DECAY_SCALE']          = '1.5'   # Opt-in GDN decay scaling (1.0=OFF, 1.5-2.0 shorter CoT)
        $envMap['STRATA_THINK_HESITATION_PENALTY'] = '-2.0'
        $envMap['STRATA_THINK_DEFAULT_BUDGET']     = '768'
        $envMap['STRATA_PLE_CP2_PATH']             = $PleCp2Path
        $envMap['STRATA_PLE_RAM_NOPIN']            = '1'
        $envMap['STRATA_WDDM_VRAM_SUPERVISOR']     = '1'

        $cliArgs = @(
            'serve',
            '--model', $resolvedModel,
            '--host', $BindHost,
            '--port', "$Port",
            '--max-context', '262144',
            '--prefill', '8192',
            '--kv', 'int8'
        )
    }
}

if ($ExtraArgs.Count -gt 0) {
    $cliArgs += $ExtraArgs
}

# Re-assert GPU_MAX_HW_QUEUES is UNSET immediately before applying process env & launch
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue

Write-Host "=== Strata PR #14 Qwen4-35B-A3B Win11 Launcher [Preset: $Preset] ===" -ForegroundColor Cyan
Write-Host '  GPU_MAX_HW_QUEUES = <UNSET> (enforced for RX 7800 XT gfx1101)' -ForegroundColor Yellow
foreach ($k in $envMap.Keys) {
    [Environment]::SetEnvironmentVariable($k, $envMap[$k], 'Process')
    Write-Host ("  {0} = {1}" -f $k, $envMap[$k])
}
Write-Host ("Command: {0} {1}" -f $resolvedBinary, ($cliArgs -join ' ')) -ForegroundColor Green

if ($DryRun) {
    Write-Host '[DryRun] Command verified; exiting without launching process.' -ForegroundColor Yellow
    exit 0
}

if (-not (Test-Path -LiteralPath $resolvedBinary)) {
    throw "Binary not found: $resolvedBinary"
}

$proc = Start-Process -FilePath $resolvedBinary -ArgumentList $cliArgs -NoNewWindow -PassThru
$proc.WaitForExit()
exit $proc.ExitCode
