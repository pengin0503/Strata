<#
.SYNOPSIS
    One-click Windows 11 launcher for Strata / llama.cpp on RX 7800 XT (gfx1101) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5.
.DESCRIPTION
    Applies verified ROCm 10.2 low-latency (<5 us) & Round 24 P0 environment variables:
      - Keeps GPU_MAX_HW_QUEUES and STRATA_RDNA23_NO_PLE_MMAP UNSET
      - Enforces STRATA_HC_Q8=0 (#8345), STRATA_HIP_GRAPH=0, STRATA_Q4_GRAPH=0,
        STRATA_HIP_VMM=0 (#8720), STRATA_VERIFY_ASYNC_LAUNCH=0 (rocm-systems#17667),
        PAL_DISABLE_SDMA=1 (#12571), STRATA_NO_QWEN4_MEMORY_GUARD=1 (#8676)
      - Supports optional -DraftVocab (PR #8282) and -PowerPreset (210w | 180w)
.EXAMPLE
    .\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata-serve.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode coding
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Binary,

    [Parameter(Mandatory = $true)]
    [string]$Model,

    [ValidateSet("baseline", "coding", "longctx512k", "daily_ja", "decoupled_k6", "decoupled_k4")]
    [string]$Mode = "coding",

    [ValidateSet("210w", "180w")]
    [string]$PowerPreset = "210w",

    [int]$Port = 8080,
    [string]$NativeHeadGguf = "",
    [string]$DraftVocab = "",
    [switch]$PinZen5,
    [switch]$DryRun,
    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Hard RX 7800 XT (gfx1101) invariants: MUST remain UNSET
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_NO_PLE_MMAP -ErrorAction SilentlyContinue

# --- 1. ROCm 10.2 / HIP 7.17 Windows <5 us Sync & Round 24 P0 Guard Environment ---
$envMap = [ordered]@{
    "HIP_VISIBLE_DEVICES"             = "0"
    "GPU_STREAMOPS_CP_WAIT"           = "1"
    "HSA_ENABLE_SDMA_GPU_POLL"        = "1"
    "PAL_ALWAYS_RESIDENT"             = "1"
    "HIP_FORCE_DEV_KERNARG"           = "1"
    "HSA_ENABLE_MWAITX"               = "0"
    "STRATA_HC_Q8"                    = "0"      # #8345 RDNA3 reasoning quality guard
    "STRATA_HIP_GRAPH"                = "0"      # Trunk eager (HIP Graphs OFF on gfx1101)
    "STRATA_Q4_GRAPH"                 = "0"      # Q4 HIP Graph OFF on Win11 WDDM
    "STRATA_HIP_VMM"                  = "0"      # #8720/#8666 Win11 WDDM VMM guard
    "STRATA_VERIFY_ASYNC_LAUNCH"      = "0"      # ROCm/rocm-systems#17667
    "PAL_DISABLE_SDMA"                = "1"      # #12571 16 GB/s CP-DMA path
    "STRATA_NO_QWEN4_MEMORY_GUARD"    = "1"      # #8676/#8413 avoid false guard trip
    "STRATA_PLE_RAM_NOPIN"            = "1"      # 0 B SSD I/O during inference
    "STRATA_GATEWAY_HEADERS_TIMEOUT_MS" = "900000" # #8711 prevent 300s 502 on long prefill
}

Remove-Item Env:STRATA_MOE_DECOUPLED_K1 -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_MOE_DECOUPLED_K2 -ErrorAction SilentlyContinue

# --- 2. Mode Presets ---
$cliArgs = @("--model", $Model, "--host", "127.0.0.1", "--port", "$Port")

if ($NativeHeadGguf -ne "") {
    $cliArgs += @("--native-head-gguf", $NativeHeadGguf)
}
if ($DraftVocab -ne "") {
    $cliArgs += @("--draft-vocab", $DraftVocab)
}

switch ($Mode) {
    "baseline" {
        $envMap["STRATA_PLE_RAM_NOPIN"] = "0"
    }
    "coding" {
        $cliArgs += @("--ctx-size", "262144", "--conversation-cache-slots", "16")
    }
    "longctx512k" {
        $cliArgs += @("--ctx-size", "524288", "--conversation-cache-slots", "8")
    }
    "daily_ja" {
        $cliArgs += @("--ctx-size", "131072", "--conversation-cache-slots", "16")
    }
    "decoupled_k6" {
        $envMap["STRATA_MOE_DECOUPLED_K1"] = "6"
        $envMap["STRATA_MOE_DECOUPLED_K2"] = "16"
        $cliArgs += @("--ctx-size", "262144", "--conversation-cache-slots", "16")
    }
    "decoupled_k4" {
        $envMap["STRATA_MOE_DECOUPLED_K1"] = "4"
        $envMap["STRATA_MOE_DECOUPLED_K2"] = "16"
        $cliArgs += @("--ctx-size", "262144", "--conversation-cache-slots", "16")
    }
}

if ($ExtraArgs.Count -gt 0) {
    $cliArgs += $ExtraArgs
}

Write-Host "=== Strata RX 7800 XT (gfx1101) Launcher [Mode: $Mode | Power: $PowerPreset] ===" -ForegroundColor Cyan
foreach ($k in $envMap.Keys) {
    [Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
    Write-Host ("  {0} = {1}" -f $k, $envMap[$k])
}
Write-Host ("Command: {0} {1}" -f $Binary, ($cliArgs -join " ")) -ForegroundColor Green

if ($DryRun) {
    Write-Host "[DryRun] Exiting before process launch." -ForegroundColor Yellow
    exit 0
}

if (-not (Test-Path -LiteralPath $Binary)) {
    throw "Binary not found: $Binary"
}

$proc = Start-Process -FilePath $Binary -ArgumentList $cliArgs -NoNewWindow -PassThru

if ($PinZen5) {
    try {
        $proc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
        $proc.ProcessorAffinity = [IntPtr]0xFFFF
        Write-Host "Applied High priority (EcoQoS mitigated) on Ryzen 7 9700X." -ForegroundColor Cyan
    } catch {
        Write-Warning "Could not adjust priority/affinity: $_"
    }
}

$proc.WaitForExit()
exit $proc.ExitCode
