param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$BuildDir = "build-gfx1101-verify",
    [switch]$BuildHip,
    [switch]$RunSweep,
    [switch]$SkipSweep,
    [string]$SweepArms = "base_mtp,dflash2_s6,decode_bundle,mmvf_wave,q8_wave,attn_rdna3_dpp,kv_q8_wide,dp4a_r2,dp4a_dsy,ple_hot_256m,wave25_exact_combo"
)

$ErrorActionPreference = "Stop"
Set-Location $RepoRoot

Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = "0"

# Ensure Wave 25 patches are applied cleanly before testing/building
& pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot "tools\apply_wave25_patches.ps1")
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "=== Stage 1: Python Invariant & Day-0 Tests ==="
& python -m unittest tools/test_wave25_invariants.py tools/test_qwen4_27b_day0.py terminal/tests/terminal/test_run_context.py -v
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "=== Stage 2: Node.js WDDM Supervisor Tests ==="
if (Get-Command node -ErrorAction SilentlyContinue) {
    & node --test tests/wddm_vram_supervisor_test.mjs
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

Write-Host "=== Stage 3: Zero-Spill Audit (New / Modified HIP Kernels) ==="
$auditScript = Join-Path $RepoRoot "tools\zero_spill_audit.ps1"
if (Test-Path $auditScript) {
    $targets = @(
        "engine\src\kernels\cuda\dflash2.cu",
        "engine\src\kernels\cuda\native_bf16.cu",
        "engine\src\kernels\cuda\native_mmvq.cu",
        "engine\src\kernels\cuda\qsa_decode_attn.cu",
        "engine\src\kernels\cuda\kv_q8.cu",
        "engine\src\kernels\hip\hip_unsloth_dp4a.cu"
    )
    foreach ($t in $targets) {
        Write-Host "  Auditing $t ..."
        & pwsh -NoProfile -ExecutionPolicy Bypass -File $auditScript -KernelFile $t
        if ($LASTEXITCODE -ne 0) { Write-Warning "Zero-spill audit flagged $t (review before promoting to default ON)" }
    }
}

if ($BuildHip) {
    Write-Host "=== Stage 4: HIP Build (gfx1101, q4_lite) ==="
    & cmake -S engine -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_ARCH=gfx1101 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON
    if ($LASTEXITCODE -ne 0) { exit 1 }
    & cmake --build $BuildDir --target strata mmvf_wave_parity q8_wave_parity -j 8
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

if ($RunSweep -and -not $SkipSweep) {
    Write-Host "=== Stage 5: Wave 25 A/B Mega Sweep ==="
    & python bench-results\run_wave25_mega_sweep.py --strata (Join-Path $BuildDir "strata.exe") --arms $SweepArms
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

Write-Host "=== VERIFY-WAVE25-RX7800XT: ALL STAGES COMPLETED ==="
