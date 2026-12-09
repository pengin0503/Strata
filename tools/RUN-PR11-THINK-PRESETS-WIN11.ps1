#Requires -Version 5.1
<#
.SYNOPSIS
    Applies PR #11/#12 opt-in environment presets for Windows 11 (RX 7800 XT 14.50 GiB Safe Cap + 32 GB DDR5)
    targeting Qwen4-35B-A3B (primary) and Qwen4-Flash 125B (32 GB + NVMe 3-tier).
.EXAMPLE
    . .\tools\RUN-PR11-THINK-PRESETS-WIN11.ps1 -Preset ThinkEfficient
    . .\tools\RUN-PR11-THINK-PRESETS-WIN11.ps1 -Preset Flash32GB
#>
[CmdletBinding()]
param(
    [ValidateSet('Baseline', 'ThinkEfficient', 'AdaptiveLoop', 'Flash32GB')]
    [string]$Preset = 'ThinkEfficient'
)

# Enforce critical RX 7800 XT invariant: GPU_MAX_HW_QUEUES MUST BE UNSET
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue

# Clear all PR #11 opt-in vars first (strict default-OFF baseline)
$vars = @(
    'STRATA_HIP_SAFE_CAP_MIB',
    'STRATA_THINK_HESITATION_PENALTY',
    'STRATA_THINK_DEFAULT_BUDGET',
    'STRATA_ALESHA_V3_ADAPTIVE',
    'STRATA_ALESHA_V3_THINK_ONLY',
    'STRATA_ALESHA_V3_HOLD_TOKENS',
    'STRATA_IO_PF_SCHED',
    'STRATA_IO_PF_SORT_CONF',
    'STRATA_WIN32_PVM_BLOB',
    'STRATA_ALESHA_V3_NT_LOADS'
)
foreach ($v in $vars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }

# Always enforce RX 7800 XT 14.50 GiB Safe HIP Cap unless Baseline
if ($Preset -ne 'Baseline') {
    $env:STRATA_HIP_SAFE_CAP_MIB = '14848'
}

switch ($Preset) {
    'Baseline' {
        Write-Host '[PR12] Preset=Baseline (all opt-in switches OFF, GPU_MAX_HW_QUEUES unset)' -ForegroundColor Yellow
    }
    'ThinkEfficient' {
        # Qwen4-35B-A3B primary: cut quantized overthinking errors, cap </think>, enable Win11 experts.bin PVM
        $env:STRATA_THINK_HESITATION_PENALTY = '-2.0'
        $env:STRATA_THINK_DEFAULT_BUDGET     = '768'
        $env:STRATA_IO_PF_SORT_CONF          = '1'
        $env:STRATA_WIN32_PVM_BLOB           = '1'
        Write-Host '[PR12] Preset=ThinkEfficient (hesitation=-2.0, budget=768, win32_pvm_blob=1, VRAM_cap=14848 MiB)' -ForegroundColor Green
    }
    'AdaptiveLoop' {
        # Dormant asset for future natively loop-pretrained models (ineffective on current Qwen4-35B-A3B; mutually exclusive with MTP/DFlash2)
        $env:STRATA_ALESHA_V3_THINK_ONLY     = '1'
        $env:STRATA_ALESHA_V3_HOLD_TOKENS    = '4'
        $env:STRATA_ALESHA_V3_NT_LOADS       = '1'
        $env:STRATA_WIN32_PVM_BLOB           = '1'
        $env:STRATA_THINK_HESITATION_PENALTY = '-2.0'
        $env:STRATA_THINK_DEFAULT_BUDGET     = '768'
        Write-Host '[PR12] Preset=AdaptiveLoop (dormant asset; see RX7800XT_MEASURED_LEDGER.md)' -ForegroundColor Cyan
    }
    'Flash32GB' {
        # Qwen4-Flash 125B-A6B + 51B PLE on permanent 32 GB DDR5 + RX 7800 XT + NVMe
        $env:STRATA_IO_PF_SCHED              = '1'
        $env:STRATA_IO_PF_SORT_CONF          = '1'
        $env:STRATA_WIN32_PVM_BLOB           = '1'
        $env:STRATA_THINK_HESITATION_PENALTY = '-2.0'
        $env:STRATA_THINK_DEFAULT_BUDGET     = '768'
        Write-Host '[PR12] Preset=Flash32GB (32GB+NVMe win32_pvm_blob=1 + confidence-sorted prefetch + think controls)' -ForegroundColor Magenta
    }
}
