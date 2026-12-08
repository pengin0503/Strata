<#
.SYNOPSIS
  Windows 11 Zero-SSD Launcher for Qwen4-35B-A3B-Balanced.strata + PLE-Q4 + JA NoZhLeak Head
  Target: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM / 14.50 GiB safe HIP cap) + Ryzen 7 9700X + 32 GB DDR5

.DESCRIPTION
  Automates the Wave 10 priority Strata upgrade:
    - Qwen4-35B-A3B-Balanced.strata (22.64 GB, QAT 4.85 avg bpw, Top-1 96.788%, KL 0.026649)
    - Qwen4-35B-A3B-PLE-Q4.gguf     (11.52 GB, RAM-resident, 0 VRAM; blocks accidental PLE-Q8_0 SSD spill)
    - Optional: output-head-ja.gguf (428 MiB from mattyatea JA-NoZhLeak via --native-head-gguf)
    - Optional: MTP.strata          (0.38 GB lossless speculative decoding)
    - Optional: Loop.safetensors    (0.15 GB 2-step deep reasoning mode)

  Enforces strict gfx1101 guardrails:
    - HIP_VISIBLE_DEVICES=0 (isolates dGPU from 9700X iGPU)
    - GPU_MAX_HW_QUEUES UNSET (NEVER 1 [-38% 16K prefill] or 6 [TheRock #9306])
    - STRATA_HC_Q8=0 (#8345) & STRATA_HIP_GRAPH=0
    - STRATA_PARTIAL_PIN_GIB=13.42
    - STRATA_PLE_RAM_NOPIN=1 (avoids Windows VirtualLock exhaustion)
    - Vision disabled by default until Strata 0.2.28 AMD fix (#7905/#8063)
#>

[CmdletBinding()]
param(
    [string]$StrataExe      = "K:\Strata\build\Release\strata-q4-lite.exe",
    [string]$ModelPath      = "K:\Models\Qwen4-35B-A3B-Strata\Qwen4-35B-A3B-Balanced.strata",
    [string]$PlePath        = "K:\Models\Qwen4-35B-A3B-Strata\Qwen4-35B-A3B-PLE-Q4.gguf",
    [string]$JaHeadGguf     = "K:\Models\Qwen4-35B-A3B-Strata\output-head-ja.gguf",
    [string]$MtpPath        = "K:\Models\Qwen4-35B-A3B-Strata\MTP.strata",
    [string]$LoopPath       = "",
    [int]$ContextSize       = 65536,
    [string]$KvCacheType    = "k8v8",
    [int]$Port              = 8080,
    [switch]$DisableMtp,
    [switch]$EnableLoop,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# 1. Guardrail: Block PLE-Q8_0 (21.76 GB -> 44.4 GB total -> guaranteed SSD swap on 32 GB RAM)
if ($PlePath -match "Q8_0|BF16|F16") {
    throw "BLOCKED: '$PlePath' exceeds 32 GB DDR5 Zero-SSD budget alongside Balanced.strata (22.64 GB). Use PLE-Q4.gguf (11.52 GB)."
}

# 2. Check available physical RAM (Balanced + PLE-Q4 needs ~18-20 GiB free RAM after 13.42-14.5 GiB VRAM)
$os = Get-CimInstance Win32_OperatingSystem
$freeRamGib = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
Write-Host "[Preflight] Free System RAM: $freeRamGib GiB (recommended >= 19.5 GiB for Zero-SSD Balanced + PLE-Q4)" -ForegroundColor Cyan
if ($freeRamGib -lt 18.0) {
    Write-Warning "Free RAM ($freeRamGib GiB) is tight for Balanced.strata + PLE-Q4. Close browsers/Docker to maintain 0 B SSD I/O."
}

# 3. Set mandatory RX 7800 XT (gfx1101) Windows 11 environment variables
$env:HIP_VISIBLE_DEVICES    = "0"
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HC_Q8           = "0"      # #8345 RDNA3 quality guard
$env:STRATA_HIP_GRAPH       = "0"      # Trunk eager (HIP Graphs OFF)
$env:STRATA_PARTIAL_PIN_GIB = "13.42"
$env:STRATA_PLE_RAM_NOPIN   = "1"
$env:STRATA_GDN_NAN_GUARD   = "1"
$env:STRATA_GFX1101_V7      = "1"
$env:STRATA_V8_MULTIMODEL   = "1"

# 4. Build argument list
$argsList = @(
    "--model", $ModelPath,
    "--ple", $PlePath,
    "--ctx-size", $ContextSize,
    "--kv-type", $KvCacheType,
    "--port", $Port,
    "--no-vision"
)

if ((Test-Path $JaHeadGguf) -or $DryRun) {
    $argsList += @("--native-head-gguf", $JaHeadGguf)
    Write-Host "[JA Fix] Attaching JA NoZhLeak head: $JaHeadGguf" -ForegroundColor Green
} else {
    Write-Warning "JA NoZhLeak head not found at '$JaHeadGguf'. Download strata/output-head-ja.gguf from mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF to eliminate Chinese/English leakage."
}

if (-not $DisableMtp -and ((Test-Path $MtpPath) -or $DryRun)) {
    $argsList += @("--mtp", $MtpPath, "--drafting", "Auto")
    Write-Host "[MTP] Lossless MTP drafting enabled: $MtpPath" -ForegroundColor Green
} else {
    $argsList += @("--drafting", "off")
}

if ($EnableLoop -and $LoopPath -ne "") {
    $argsList += @("--loop", $LoopPath)
    Write-Host "[Loop] 2-step Loop adapter enabled: $LoopPath" -ForegroundColor Yellow
}

$cmdLine = "`"$StrataExe`" " + ($argsList -join " ")
Write-Host "`n[Launch Command]`n$cmdLine`n" -ForegroundColor White

if ($DryRun) {
    Write-Host "[DryRun] Validation complete. Remove -DryRun to start Strata." -ForegroundColor Cyan
    exit 0
}

if (-not (Test-Path $StrataExe)) { throw "Strata executable not found: $StrataExe" }
if (-not (Test-Path $ModelPath)) { throw "Model file not found: $ModelPath" }
if (-not (Test-Path $PlePath))   { throw "PLE file not found: $PlePath" }

& $StrataExe @argsList
