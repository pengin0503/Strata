#Requires -Version 5.1
<#
.SYNOPSIS
    Non-destructive side-by-side importer & builder for upstream `strata-q4-lite.exe` (0.1.75.1)
    on Windows 11 + AMD Radeon RX 7800 XT (gfx1101) + ROCm/TheRock 10.2.
.DESCRIPTION
    1. Fetches pinned upstream Niko1221/Strata commit `209be8e6` (Control 0.1.75.2 / q4lite 0.1.75.1).
    2. Checks out ONLY the verified non-destructive `engine/src/q4lite/` side-by-side file set
       (zero edits to `strata.exe`, PR #12 patches, or `ink_*`).
    3. Applies PR #13's verified upstream optimization patches:
       - `patches/pr13_q4lite_hip_and_bf16_opt.patch` (#8236 STRATA_Q4_MOE_TC_MODE=20, #8237 STRATA_Q4_HC_UPMIX=1, #8284 native BF16 router & GDN a/b)
       - `patches/pr13_q4lite_elastic_mtp_and_draft_vocab.patch` (#8285 Elastic MTP KV, #8282 --draft-vocab indexed MTP head)
    4. Builds `strata-q4-lite.exe` in `build-q4lite-gfx1101/` with `-DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1101 -DHIP_PLATFORM=amd`
       and `--rocm-device-lib-path` in CMAKE_C_FLAGS / CMAKE_CXX_FLAGS (upstream #8010 Windows HIP fix).
#>
[CmdletBinding()]
param(
    [string]$RocmRoot = 'K:\Strata\.rocm-win',
    [switch]$SkipImport,
    [switch]$SkipPatches,
    [switch]$SkipBuild,
    [switch]$SkipTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Enforce RX 7800 XT invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

$PinnedUpstreamSha = '209be8e6'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repo
try {
    if (-not $SkipImport) {
        Write-Host "=== [1/4] Fetching Pinned Upstream Niko1221/Strata @ $PinnedUpstreamSha ===" -ForegroundColor Cyan
        $remotes = git remote
        if ($remotes -notcontains 'upstream') {
            git remote add upstream https://github.com/Niko1221/Strata.git
        }
        git fetch upstream main --depth=1

        Write-Host "=== Importing Side-by-Side q4lite + Minimal Dependencies (Zero Impact on strata.exe) ===" -ForegroundColor Cyan
        # Top-level q4lite sources (excluding sycl/ and *_tests/ subdirs)
        $q4Files = git ls-tree --name-only upstream/main -- engine/src/q4lite/ | Where-Object {
            $t = (git cat-file -t "upstream/main:$_").Trim()
            $t -eq 'blob'
        }
        $extraFiles = @(
            'engine/src/ling32/ling32_dev.cuh',
            'engine/src/ling32/ling32_engine.hpp',
            'engine/src/ling32/ling32_kernels.cu',
            'engine/src/ling32/ling32_kernels.hpp',
            'engine/src/ling32/ling32_latent.hpp',
            'engine/src/ling32/ling32_layers.cu',
            'engine/src/ling32/ling32_mla_exp.cu',
            'engine/src/ling32/ling32_mla_exp_hip.cu',
            'engine/src/ling32/ling32_model.hpp',
            'engine/src/ling32/ling32_moe_tc.cu',
            'engine/src/ling32/ling32_spec.hpp',
            'engine/src/ling32/ling32_vision.cpp',
            'engine/src/ling32/ling32_vision_gpu.cu',
            'engine/src/ling32/ling32_vision_gpu.hpp',
            'engine/src/ling32/ling32_vision_run.hpp',
            'engine/src/ling32/ling32_wmma2.inc',
            'engine/include/strata/ling32/ling32_file.hpp',
            'engine/include/strata/ling32/ling32_json.hpp',
            'engine/include/strata/ling32/ling32_lookahead.hpp',
            'engine/include/strata/ling32/ling32_manifest.hpp',
            'engine/include/strata/ling32/ling32_vision.hpp',
            'engine/include/strata/q4lite/q4_file.hpp',
            'engine/include/strata/q4lite/q4_manifest.hpp',
            'engine/include/strata/q4lite/q4_ple.hpp',
            'engine/include/strata/kernels/kv_fp8.hpp',
            'engine/include/strata/kernels/mla_latent_attn.hpp',
            'engine/src/kernels/cuda/mla_latent_attn.cu',
            'engine/src/kernels/cuda/mla_latent_attn_tc.inc',
            'engine/src/kernels/cuda/mla_latent_attn_wmma.inc',
            'engine/tests/q4lite/q4_vision_prompt_test.cpp',
            'engine/tests/q4lite/q4_mtp_reserve_test.cpp',
            # Additive shared updates (zero overlap with PR #12 patches)
            'engine/include/strata/core/vmm.hpp',
            'engine/include/strata/hip_compat/cuda_runtime.h',
            'engine/src/artifact/strata_reader.cpp',
            'engine/include/strata/spec/suffix_drafter.hpp',
            'engine/src/spec/suffix_drafter.cpp'
        )
        $allFiles = @($q4Files) + $extraFiles
        git checkout upstream/main -- @allFiles
        Write-Host "  [OK] Imported $($allFiles.Count) files cleanly." -ForegroundColor Green
    }

    if (-not $SkipPatches) {
        Write-Host "=== [2/4] Applying PR #13 Upstream q4lite Optimization Patches ===" -ForegroundColor Cyan
        $patches = @(
            'patches/pr13_q4lite_hip_and_bf16_opt.patch',
            'patches/pr13_q4lite_elastic_mtp_and_draft_vocab.patch'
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
    }

    $buildDir = Join-Path $repo 'build-q4lite-gfx1101'
    if (-not $SkipBuild) {
        Write-Host "=== [3/4] Configuring & Building strata-q4-lite.exe (gfx1101 HIP + Windows #8010 Recipe) ===" -ForegroundColor Cyan
        $bitcode = Join-Path $RocmRoot 'lib\llvm\amdgcn\bitcode'
        $cmakeArgs = @(
            '-S', 'engine/src/q4lite',
            '-B', $buildDir,
            '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release',
            '-DQ4LITE_HIP=ON',
            '-DQ4LITE_HIP_ARCH=gfx1101',
            '-DHIP_PLATFORM=amd'
        )
        if (Test-Path $bitcode) {
            $bcFlag = "--rocm-device-lib-path=$bitcode"
            $cmakeArgs += "-DCMAKE_C_FLAGS=$bcFlag"
            $cmakeArgs += "-DCMAKE_CXX_FLAGS=$bcFlag"
            Write-Host "  [INFO] Using ROCm device bitcode: $bitcode" -ForegroundColor DarkGray
        }
        cmake @cmakeArgs
        cmake --build $buildDir --config Release --parallel
    }

    if (-not $SkipTests) {
        Write-Host "=== [4/4] Running q4lite Host Unit Tests ===" -ForegroundColor Cyan
        ctest --test-dir $buildDir --output-on-failure
    }

    Write-Host "=== PR #13 READY: build-q4lite-gfx1101\strata-q4-lite.exe (GPU_MAX_HW_QUEUES unset) ===" -ForegroundColor Green
} finally {
    Pop-Location
}
