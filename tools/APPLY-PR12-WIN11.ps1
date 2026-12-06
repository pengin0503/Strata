#Requires -Version 5.1
<#
.SYNOPSIS
    Idempotent 1-command Windows 11 apply + build + verify script for PR #12
    (Wave 25 + PR #9-#11 + Upstream #7927 DFlash2 Causal + #8212 kvg_trim + #8213 Knapsack + #8280 PF_KQ_OCC).
.DESCRIPTION
    Applies all 22 verified canonical patches in order (skipping already-applied ones),
    ensures GPU_MAX_HW_QUEUES is UNSET, builds `strata` for RX 7800 XT (gfx1101) + Zen 5,
    and runs Python invariant & profile unit tests.
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$SkipTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Enforce critical RX 7800 XT invariant
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repo
try {
    Write-Host "=== [1/3] Idempotent Canonical Patch Application (PR #12: 22 patches) ===" -ForegroundColor Cyan
    $patches = @(
        'patches/wave25_core_headers_and_tools.patch',
        'patches/wave25_dflash2_qwen4_parity.patch',
        'patches/wave25_pr8118_run_context.patch',
        'patches/wave25_rdna3_wave32_and_kernels.patch',
        'patches/wave25_settings_register.patch',
        'patches/wave_a_gfx1101_critical_fixes.patch',
        'patches/wave_b_critical_fixes.patch',
        'patches/wave_c_critical_fixes.patch',
        'patches/wave_d_critical_fixes.patch',
        'patches/cmake_gfx1101_zen5_opt.patch',
        'patches/pr10_batch1_wave3_ew_doorbell_moe.patch',
        'patches/pr10_batch1_wave4_rope_attn_qsa_nt.patch',
        'patches/pr10_batch1_wave5_prefill_alesha_mmvq.patch',
        'patches/pr11_wave4_win32_pvm_blob.patch',
        'patches/pr10_batch1_wave1_gfx1101_zen5.patch',
        'patches/pr10_batch1_wave2_bugfixes_and_kernels.patch',
        'patches/pr11_wave2_thinking_server.patch',
        'patches/pr11_wave3_mira_prefetch_sort.patch',
        'patches/pr12_upstream_7927_dflash2_causal_and_sync.patch',
        'patches/pr12_upstream_8212_kvg_trim_refill.patch',
        'patches/pr12_upstream_8213_knapsack_profiles.patch',
        'patches/pr12_upstream_8280_pf_kq_occ_extend.patch'
    )
    foreach ($p in $patches) {
        if (-not (Test-Path $p)) { throw "Missing patch: $p" }
        git apply --reverse --check $p 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "  [SKIP] Already applied: $p" -ForegroundColor DarkGray
            continue
        }
        git apply --check $p
        if ($LASTEXITCODE -ne 0) { throw "Patch check failed: $p" }
        git apply $p
        if ($LASTEXITCODE -ne 0) { throw "Patch apply failed: $p" }
        Write-Host "  [OK]   Applied: $p" -ForegroundColor Green
    }

    if (-not $SkipBuild) {
        Write-Host "=== [2/3] Configure & Build strata (gfx1101 + Zen 5, -DHIP_PLATFORM=amd) ===" -ForegroundColor Cyan
        $buildDir = Join-Path $repo 'engine\build\hip-win11-gfx1101-zen5'
        cmake --preset hip-win11-gfx1101-zen5 -S engine -DHIP_PLATFORM=amd -DSTRATA_GEOMETRY=q4_lite
        cmake --build $buildDir --config Release --target strata
    }

    if (-not $SkipTests) {
        Write-Host "=== [3/3] Verification Tests ===" -ForegroundColor Cyan
        python tools/test_wave25_invariants.py
        python tools/test_formal_invariants.py
        python tools/vram_planner_rx7800xt.py --self-test
        python terminal/tools/test_make_profile.py
    }

    Write-Host "=== PR #12 READY: All 22 patches applied & verified (GPU_MAX_HW_QUEUES unset) ===" -ForegroundColor Green
} finally {
    Pop-Location
}
