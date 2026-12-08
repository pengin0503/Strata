<#
.SYNOPSIS
    Safe 1-case-per-process wrapper for Strata `tune_hipblaslt` on Windows 11 + ROCm 10.2.0 (`gfx1101`).
.DESCRIPTION
    Works around Strata #1233 where a single failing GEMM shape (`hipErrorInvalidDeviceFunction 98`)
    aborts `tune_hipblaslt` without writing `--tuning-out`. Runs each (M, N, K) shape in an isolated
    process, collects every successful JSON entry, and merges them into a single tuning file.
    Always A/B test with `STRATA_HIPBLASLT_TUNING=<out>` on both cold prefill and decode (Strata #6378).
#>
param(
    [string]$TuneExe = ".\build-hip\Release\tune_hipblaslt.exe",
    [string]$OutFile = ".\gfx1101_qwen4_hipblaslt_tuning.json",
    [string]$TempDir = ".\tmp_hipblaslt_cases",
    [int]$Warmup = 10,
    [int]$Iters = 50
)

$ErrorActionPreference = "Continue"

# Enforce safe RX 7800 XT ROCm 10.2.0 Windows settings (GPU_MAX_HW_QUEUES must remain UNSET: =1 -38% 16K prefill, =6 TheRock #9306)
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = "0"
$env:STRATA_HC_Q8 = "0"
$env:STRATA_HIP_GRAPH = "0"
$env:PAL_ALWAYS_RESIDENT = "1"
$env:HIP_FORCE_DEV_KERNARG = "1"

if (-not (Test-Path $TuneExe)) {
    Write-Error "tune_hipblaslt executable not found at: $TuneExe"
    exit 1
}

New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

# Core Qwen4-35B-A3B shapes (hidden=2048, moe_inter=512, qsa_q=4096, gdn_v=4096, prefill chunks)
$Shapes = @(
    @{ M = 1;    N = 2048; K = 2048 },
    @{ M = 4;    N = 2048; K = 2048 },
    @{ M = 8;    N = 2048; K = 2048 },
    @{ M = 16;   N = 2048; K = 2048 },
    @{ M = 64;   N = 2048; K = 2048 },
    @{ M = 256;  N = 2048; K = 2048 },
    @{ M = 512;  N = 2048; K = 2048 },
    @{ M = 2048; N = 2048; K = 2048 },
    @{ M = 4096; N = 2048; K = 2048 },
    @{ M = 64;   N = 4096; K = 2048 },
    @{ M = 512;  N = 4096; K = 2048 },
    @{ M = 2048; N = 4096; K = 2048 },
    @{ M = 4096; N = 4096; K = 2048 },
    @{ M = 64;   N = 2048; K = 4096 },
    @{ M = 512;  N = 2048; K = 4096 },
    @{ M = 2048; N = 2048; K = 4096 },
    @{ M = 64;   N = 512;  K = 2048 },
    @{ M = 256;  N = 512;  K = 2048 },
    @{ M = 512;  N = 512;  K = 2048 }
)

$MergedEntries = @()
$Passed = 0
$Failed = 0

foreach ($s in $Shapes) {
    $tag = "M$($s.M)_N$($s.N)_K$($s.K)"
    $caseOut = Join-Path $TempDir "$tag.json"
    if (Test-Path $caseOut) { Remove-Item $caseOut -Force }

    Write-Host "[tune_hipblaslt] Running isolated case $tag ..." -ForegroundColor Cyan
    $proc = Start-Process -FilePath $TuneExe `
        -ArgumentList @("--m", $s.M, "--n", $s.N, "--k", $s.K, "--warmup", $Warmup, "--iters", $Iters, "--tuning-out", $caseOut) `
        -NoNewWindow -Wait -PassThru

    if ($proc.ExitCode -eq 0 -and (Test-Path $caseOut)) {
        try {
            $json = Get-Content $caseOut -Raw | ConvertFrom-Json
            if ($json -is [System.Array]) {
                $MergedEntries += $json
            } elseif ($null -ne $json.entries) {
                $MergedEntries += $json.entries
            } else {
                $MergedEntries += $json
            }
            $Passed++
            Write-Host "  OK: $tag" -ForegroundColor Green
        } catch {
            $Failed++
            Write-Warning "  Parse failed for $tag : $_"
        }
    } else {
        $Failed++
        Write-Warning "  SKIPPED (exit=$($proc.ExitCode)): $tag (isolated from other cases)"
    }
}

$FinalPayload = @{
    arch = "gfx1101"
    generated_at = (Get-Date).ToString("o")
    passed_cases = $Passed
    failed_cases = $Failed
    entries = $MergedEntries
}

$FinalPayload | ConvertTo-Json -Depth 10 | Set-Content -Path $OutFile -Encoding UTF8
Write-Host "`nDone! Passed=$Passed Failed=$Failed -> $OutFile" -ForegroundColor Yellow
Write-Host "Set `$env:STRATA_HIPBLASLT_TUNING = '$((Resolve-Path $OutFile).Path)' and A/B benchmark cold prefill + decode."
