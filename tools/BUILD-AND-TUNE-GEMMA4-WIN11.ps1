#Requires -Version 5.1
<#
.SYNOPSIS
    Turnkey Windows 11 + AMD HIP SDK / ROCm 10.2.0 (gfx1101 / RX 7800 XT)
    Ninja + clang-cl Build & hipBLASLt 1.5.0 Offline GEMM Tuner for Gemma 4
    (26B-A4B, 12B, E4B, E2B).
.DESCRIPTION
    Full Windows 11 parity with tools/BUILD-AND-TUNE-GEMMA4-ROCM102-LINUX.sh:
      - Stage 1 (build): Ninja + clang-cl / HIP SDK Release build targeting gfx1101
        with GGML_HIP=ON, GGML_VULKAN=OFF, GGML_HIP_NO_VMM=ON, GGML_HIP_GRAPHS=ON,
        GGML_HIP_ROCWMMA_FATTN=OFF, GGML_HIP_MMQ_MFMA=OFF, GGML_CUDA_FA=ON.
      - Stage 2 (tune): hipBLASLt 1.5.0 offline GEMM tuning across all 20 Gemma 4
        (M, K) shapes x 8 N-buckets (1, 2, 4, 64, 128, 256, 512, 1024).
      - Enforces Windows 11 RX 7800 XT invariants: STRATA_HIP_GRAPH=0,
        STRATA_HIP_SAFE_CAP_MIB=14848 (14.50 GiB WDDM cap), HIP_VISIBLE_DEVICES=0,
        and unsets GPU_MAX_HW_QUEUES and HSA_OVERRIDE_GFX_VERSION.
.EXAMPLE
    .\tools\BUILD-AND-TUNE-GEMMA4-WIN11.ps1 -Mode all -LlamaDir ..\llama.cpp -DryRun
    .\tools\BUILD-AND-TUNE-GEMMA4-WIN11.ps1 -Mode build -LlamaDir K:\llama.cpp -Jobs 8
    .\tools\BUILD-AND-TUNE-GEMMA4-WIN11.ps1 -Mode tune -UseStreamK -OutFile gemma4_gfx1101_win11_rocm102.txt
#>
[CmdletBinding()]
param(
    [ValidateSet("build", "tune", "all")]
    [string]$Mode = "all",

    [string]$LlamaDir = "",
    [string]$BuildDir = "build-win11-rocm102-gemma4",
    [string]$OutFile = "gemma4_gfx1101_win11_rocm102.txt",
    [string]$HipPath = "",
    [int]$Jobs = 8,
    [switch]$UseStreamK,

    [ValidateSet("f16_r", "bf16_r")]
    [string]$LtAbType = "",

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ------------------------------------------------------------------------------
# Windows 11 RX 7800 XT (gfx1101) Environment Hygiene
# ------------------------------------------------------------------------------
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:ROCBLAS_USE_HIPBLASLT_BATCHED -ErrorAction SilentlyContinue

$env:HIP_VISIBLE_DEVICES = "0"
$env:STRATA_HIP_GRAPH = "0"
$env:STRATA_HIP_SAFE_CAP_MIB = "14848"

if ([string]::IsNullOrWhiteSpace($LlamaDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:LLAMA_CPP_DIR)) {
        $LlamaDir = $env:LLAMA_CPP_DIR
    } else {
        $LlamaDir = "..\llama.cpp"
    }
}

if ([string]::IsNullOrWhiteSpace($LtAbType)) {
    if (-not [string]::IsNullOrWhiteSpace($env:LT_AB_TYPE)) {
        $LtAbType = $env:LT_AB_TYPE
    } else {
        $LtAbType = "f16_r"
    }
}

function Resolve-Win11HipPath {
    param([string]$Requested)

    if (-not [string]::IsNullOrWhiteSpace($Requested)) {
        return $Requested
    }
    if (-not [string]::IsNullOrWhiteSpace($env:HIP_PATH)) {
        return $env:HIP_PATH.TrimEnd('\')
    }
    $candidates = @(
        "K:\Strata\.rocm-win",
        "C:\Program Files\AMD\ROCm\10.2",
        "C:\Program Files\AMD\ROCm\7.2",
        "C:\Program Files\AMD\ROCm\6.4"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) {
            return $c
        }
    }
    $rocmBase = "C:\Program Files\AMD\ROCm"
    if (Test-Path -LiteralPath $rocmBase) {
        $latest = Get-ChildItem -LiteralPath $rocmBase -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            Select-Object -First 1
        if ($null -ne $latest) {
            return $latest.FullName
        }
    }
    return "C:\Program Files\AMD\ROCm\10.2"
}

function Format-CommandLine {
    param(
        [string]$Exe,
        [string[]]$ArgList
    )
    $parts = @($Exe)
    foreach ($a in $ArgList) {
        if ($a -match '[\s";]') {
            $parts += ('"' + ($a -replace '"', '\"') + '"')
        } else {
            $parts += $a
        }
    }
    return ($parts -join " ")
}

function Invoke-StepCommand {
    param(
        [string]$Exe,
        [string[]]$ArgList,
        [hashtable]$StepEnv = @{}
    )

    if ($DryRun) {
        $envPairs = @()
        foreach ($k in ($StepEnv.Keys | Sort-Object)) {
            $envPairs += ('$env:' + $k + '="' + $StepEnv[$k] + '"')
        }
        $prefix = ""
        if ($envPairs.Count -gt 0) {
            $prefix = ($envPairs -join "; ") + "; "
        }
        Write-Host ("  [DRY-RUN] {0}{1}" -f $prefix, (Format-CommandLine -Exe $Exe -ArgList $ArgList))
        return
    }

    $savedEnv = @{}
    foreach ($k in $StepEnv.Keys) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
        [Environment]::SetEnvironmentVariable($k, [string]$StepEnv[$k], "Process")
    }
    try {
        & $Exe @ArgList
        if ($LASTEXITCODE -ne 0) {
            throw ("Command failed with exit code {0}: {1}" -f $LASTEXITCODE, (Format-CommandLine -Exe $Exe -ArgList $ArgList))
        }
    } finally {
        foreach ($k in $StepEnv.Keys) {
            [Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
        }
    }
}

$ResolvedHipPath = Resolve-Win11HipPath -Requested $HipPath
$HipBinDir = Join-Path $ResolvedHipPath "bin"
$HipClangCl = Join-Path $HipBinDir "clang-cl.exe"
$HipClangExe = Join-Path $HipBinDir "clang.exe"
$BitcodeDir = Join-Path $ResolvedHipPath "lib\llvm\amdgcn\bitcode"

if (Test-Path -LiteralPath $HipBinDir) {
    if (($env:PATH -split ';') -notcontains $HipBinDir) {
        $env:PATH = "$HipBinDir;$env:PATH"
    }
}

if ($Mode -eq "build" -or $Mode -eq "all") {
    Write-Host "=== Stage 1: Windows 11 ROCm 10.2.0 / HIP SDK (gfx1101) Ninja + clang-cl Release Build ===" -ForegroundColor Cyan
    Write-Host "  HIP_PATH         : $ResolvedHipPath"
    Write-Host "  STRATA_HIP_GRAPH : 0 (Windows 11 invariant)"
    Write-Host "  Flags            : GGML_HIP=ON, GGML_VULKAN=OFF, GGML_HIP_ROCWMMA_FATTN=OFF, GGML_HIP_MMQ_MFMA=OFF"

    $cCompiler = "clang-cl"
    $cxxCompiler = "clang-cl"
    if (Test-Path -LiteralPath $HipClangCl) {
        $cCompiler = $HipClangCl
        $cxxCompiler = $HipClangCl
    }

    $hipCxx = $HipClangExe
    if (-not (Test-Path -LiteralPath $hipCxx)) {
        $hipCxx = (Join-Path $HipBinDir "clang++.exe")
    }

    $buildEnv = @{
        "HIP_PATH"               = $ResolvedHipPath
        "HIPCXX"                 = $hipCxx
        "STRATA_HIP_GRAPH"       = "0"
        "STRATA_HIP_SAFE_CAP_MIB" = "14848"
        "HIP_VISIBLE_DEVICES"    = "0"
    }

    $cmakeArgs = @(
        "-S", $LlamaDir,
        "-B", $BuildDir,
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_C_COMPILER=$cCompiler",
        "-DCMAKE_CXX_COMPILER=$cxxCompiler",
        "-DGGML_HIP=ON",
        "-DGGML_VULKAN=OFF",
        "-DAMDGPU_TARGETS=gfx1101",
        "-DGPU_TARGETS=gfx1101",
        "-DGGML_HIP_NO_VMM=ON",
        "-DGGML_HIP_GRAPHS=ON",
        "-DGGML_HIP_ROCWMMA_FATTN=OFF",
        "-DGGML_HIP_MMQ_MFMA=OFF",
        "-DGGML_CUDA_FA=ON",
        "-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0;q4_0-q4_0"
    )

    if (Test-Path -LiteralPath $BitcodeDir) {
        $bcFlag = "--rocm-device-lib-path=$BitcodeDir"
        $cmakeArgs += "-DCMAKE_C_FLAGS=$bcFlag"
        $cmakeArgs += "-DCMAKE_CXX_FLAGS=$bcFlag"
        Write-Host "  ROCm Bitcode     : $BitcodeDir" -ForegroundColor DarkGray
    }

    Invoke-StepCommand -Exe "cmake" -ArgList $cmakeArgs -StepEnv $buildEnv

    $buildArgs = @(
        "--build", $BuildDir,
        "--target", "llama-server", "llama-bench", "llama-perplexity", "test-backend-ops",
        "-j", "$Jobs"
    )
    Invoke-StepCommand -Exe "cmake" -ArgList $buildArgs -StepEnv $buildEnv
}

if ($Mode -eq "tune" -or $Mode -eq "all") {
    Write-Host "=== Stage 2: hipBLASLt 1.5.0 Offline GEMM Tuning for Gemma 4 (26B-A4B, 12B, E4B, E2B) ===" -ForegroundColor Cyan
    $SelMethod = 0
    if ($UseStreamK) {
        $SelMethod = 2
    }

    Write-Host "  [INFO] Windows 11 clock stability: lock RX 7800 XT clocks in AMD Adrenalin (disable Zero RPM/overlays, keep stock clocks)." -ForegroundColor Yellow

    $hipblasltBench = Join-Path $HipBinDir "hipblaslt-bench.exe"
    if (-not (Test-Path -LiteralPath $hipblasltBench)) {
        $hipblasltBench = "hipblaslt-bench.exe"
    }

    # Exact Gemma 4 (M, K) shapes across all 4 models:
    #   26B-A4B: 2112x2816, 2816x2112, 4096x2816, 2048x2816, 8192x2816, 1024x2816, 128x2816
    #   12B    : 15360x3840, 3840x15360, 4096x3840, 2048x3840
    #   E4B    : 10240x2560, 2560x10240, 256x2560, 2560x256
    #   E2B    : 6144x1536, 1536x6144, 2048x1536, 4096x1536, 256x1536
    $Shapes = @(
        @(2112, 2816), @(2816, 2112), @(4096, 2816), @(2048, 2816), @(8192, 2816), @(1024, 2816), @(128, 2816),
        @(15360, 3840), @(3840, 15360), @(4096, 3840), @(2048, 3840),
        @(10240, 2560), @(2560, 10240), @(256, 2560), @(2560, 256),
        @(6144, 1536), @(1536, 6144), @(2048, 1536), @(4096, 1536), @(256, 1536)
    )
    $NBuckets = @(1, 2, 4, 64, 128, 256, 512, 1024)

    Write-Host ("  Shapes: {0} (M,K) pairs x {1} N-buckets -> {2} (SEL_METHOD={3}, AB_TYPE={4})" -f $Shapes.Count, $NBuckets.Count, $OutFile, $SelMethod, $LtAbType)

    $tuneEnv = @{
        "HIPBLASLT_TUNING_FILE"              = $OutFile
        "HIPBLASLT_TUNING_USER_MAX_WORKSPACE" = "134217728"
        "TENSILE_SOLUTION_SELECTION_METHOD"  = "$SelMethod"
        "STRATA_HIP_GRAPH"                   = "0"
        "HIP_VISIBLE_DEVICES"                = "0"
    }

    foreach ($pair in $Shapes) {
        $M = $pair[0]
        $K = $pair[1]
        foreach ($N in $NBuckets) {
            $benchArgs = @(
                "--api_method", "c",
                "-m", "$M",
                "-n", "$N",
                "-k", "$K",
                "--a_type", $LtAbType,
                "--b_type", $LtAbType,
                "--c_type", "f32_r",
                "--d_type", "f32_r",
                "--compute_type", "f32_r",
                "--transA", "T",
                "--transB", "N",
                "--requested_solution", "-1",
                "--cold_iters", "5",
                "--iters", "20"
            )
            Invoke-StepCommand -Exe $hipblasltBench -ArgList $benchArgs -StepEnv $tuneEnv
        }
    }

    $absOut = Join-Path (Get-Location).Path $OutFile
    Write-Host "=== Done! Export at runtime in PowerShell: ===" -ForegroundColor Green
    Write-Host ('  $env:ROCBLAS_USE_HIPBLASLT="1"; $env:STRATA_HIP_GRAPH="0"; $env:HIPBLASLT_TUNING_OVERRIDE_FILE="{0}"' -f $absOut)
}
