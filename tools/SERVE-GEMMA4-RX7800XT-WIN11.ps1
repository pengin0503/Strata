#Requires -Version 5.1
<#
.SYNOPSIS
    Turnkey Windows 11 + ROCm 10.2.0 HIP SDK OpenAI-Compatible Server Launcher
    for Gemma 4 (26B-A4B, 12B Unified, E4B, E2B, gemma5-preview) on AMD RX 7800 XT 16 GB
    (gfx1101, 14.50 GiB / 14,848 MiB WDDM safe HIP cap) + Ryzen 7 9700X (Zen 5) +
    32 GB DDR5 (25.50 GiB usable RAM cap, strict 0-SSD).
.DESCRIPTION
    Full Windows 11 parity with tools/SERVE-GEMMA4-RX7800XT-LINUX.sh:
      - All presets: ja-chat, coding, 256k-vram, baseline (all STRATA_GEMMA4_*=0)
      - All variants: 26b-a4b, 12b-unified, e4b, e2b, gemma5-preview
      - EcoQoS OFF (SetProcessInformation ProcessPowerThrottling disabled + High priority)
      - STRATA_HIP_GRAPH=0 enforced unconditionally on Windows 11
      - GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, and ROCBLAS_USE_HIPBLASLT_BATCHED
        explicitly UNSET before launch
      - Global head_dim=512 Q4_0 / K8V4 / FP8 KV cache strictly FORBIDDEN guard
      - Optional Zen 5 physical core pinning (-PinZen5Cores -> 0x5554, reserving Core 0 for HIP/WDDM/DWM)
.EXAMPLE
    .\tools\SERVE-GEMMA4-RX7800XT-WIN11.ps1 -Variant 26b-a4b -Preset ja-chat -DryRun
    .\tools\SERVE-GEMMA4-RX7800XT-WIN11.ps1 -Variant 12b-unified -Preset coding -Model K:\models\gemma-4-12b-it-UD-Q6_K_XL.gguf -PinZen5Cores
    .\tools\SERVE-GEMMA4-RX7800XT-WIN11.ps1 -Variant 26b-a4b -Preset baseline -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet("26b-a4b", "12b-unified", "e4b", "e2b", "gemma5-preview")]
    [string]$Variant = "26b-a4b",

    [ValidateSet("ja-chat", "coding", "256k-vram", "baseline")]
    [string]$Preset = "ja-chat",

    [string]$Model = "",
    [string]$DraftModel = "",
    [string]$Mmproj = "",
    [switch]$NoMmprojOffload,
    [int]$Ctx = 0,
    [string]$Kv = "",
    [int]$Spec = 0,
    [switch]$NoMtp,
    [int]$MoeCacheMib = 0,
    [int]$NCpuMoe = 0,
    [string]$HipblasltOverride = "",
    [switch]$PinZen5Cores,
    [switch]$NoEcoQosOff,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8080,
    [string]$ServerBin = "",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ------------------------------------------------------------------------------
# Windows 11 WDDM Hardware Caps
# ------------------------------------------------------------------------------
$WddmVramCapGiB = 14.50
$WddmVramCapMiB = 14848
$WddmRamCapGiB  = 25.50

if ([string]::IsNullOrWhiteSpace($ServerBin)) {
    if (-not [string]::IsNullOrWhiteSpace($env:LLAMA_SERVER_BIN)) {
        $ServerBin = $env:LLAMA_SERVER_BIN
    } else {
        $ServerBin = "llama-server.exe"
    }
}

if ([string]::IsNullOrWhiteSpace($Model)) {
    if ($DryRun) {
        $Model = "gemma-4-$Variant-it.gguf"
    } else {
        throw "Error: -Model PATH is required (unless -DryRun is specified)."
    }
}

# ------------------------------------------------------------------------------
# Variant-Aware Defaults (Parity with SERVE-GEMMA4-RX7800XT-LINUX.sh)
# ------------------------------------------------------------------------------
if ($Ctx -le 0) {
    switch ($Variant) {
        "e4b" { $Ctx = 131072 }
        "e2b" { $Ctx = 131072 }
        default { $Ctx = 262144 }
    }
}

if ([string]::IsNullOrWhiteSpace($Kv)) {
    if ($Ctx -ge 262144 -or $Variant -eq "26b-a4b") {
        $Kv = "q8_0"
    } else {
        # F16 KV beats Q8_0 by +8.5% on RX 7800 XT HIP when WDDM VRAM permits
        $Kv = "f16"
    }
}

$KvNorm = $Kv.Trim().ToLowerInvariant()
if ($KvNorm -eq "fp16") {
    $KvNorm = "f16"
}

# ------------------------------------------------------------------------------
# Strict Global head_dim=512 Q4_0 / K8V4 / FP8 Forbidden Guard
# ------------------------------------------------------------------------------
if ($KvNorm -eq "q4_0" -or $KvNorm -eq "k8v4" -or $KvNorm -eq "fp8" -or $KvNorm -eq "q4") {
    throw ("Error: Global head_dim=512 KV type '{0}' is FORBIDDEN on RX 7800 XT (gfx1101) Gemma 4 (no native FP8 hardware; Q4_0/K8V4 causes KL=1.088 and breaks 640-row K=V compact sharing). Use -Kv f16 or -Kv q8_0." -f $Kv)
}
if ($KvNorm -ne "f16" -and $KvNorm -ne "q8_0") {
    throw ("Error: Unsupported KV type '{0}' on RX 7800 XT Gemma 4. Allowed values: f16, q8_0." -f $Kv)
}

# Auto MTP draft length: 2 for 26B-A4B hybrid, 3 for full-VRAM 12B/E4B/E2B
$HybridMoe = $false
if ($Variant -eq "26b-a4b" -and ($NCpuMoe -gt 0 -or $MoeCacheMib -gt 0 -or $Ctx -ge 65536)) {
    $HybridMoe = $true
}
if ($Spec -le 0) {
    if ($Variant -eq "26b-a4b" -and $HybridMoe) {
        $Spec = 2
    } else {
        $Spec = 3
    }
}

# Sampling presets (Gemma 4 Japanese optimal: DRY=0, temp=0.6..1.0, top_p=0.95, top_k=64)
$Temp = "0.8"
$TopP = "0.95"
$TopK = "64"
$MinP = "0.05"
$RepeatPen = "1.0"
switch ($Preset) {
    "ja-chat"   { $Temp = "0.8"; $TopP = "0.95"; $TopK = "64"; $MinP = "0.05"; $RepeatPen = "1.0" }
    "coding"    { $Temp = "0.6"; $TopP = "0.95"; $TopK = "64"; $MinP = "0.0";  $RepeatPen = "1.0" }
    "256k-vram" { $Temp = "0.6"; $TopP = "0.95"; $TopK = "64"; $MinP = "0.0";  $RepeatPen = "1.0" }
    "baseline"  { $Temp = "1.0"; $TopP = "0.95"; $TopK = "64"; $MinP = "0.0";  $RepeatPen = "1.0" }
}

# ------------------------------------------------------------------------------
# Windows 11 + ROCm 10.2.0 Environment Hygiene
# ------------------------------------------------------------------------------
$UnsetVars = @(
    "HSA_OVERRIDE_GFX_VERSION",
    "GPU_MAX_HW_QUEUES",
    "ROCBLAS_USE_HIPBLASLT_BATCHED"
)
foreach ($u in $UnsetVars) {
    Remove-Item "Env:$u" -ErrorAction SilentlyContinue
}

$EnvMap = [ordered]@{
    "HIP_VISIBLE_DEVICES"     = "0"
    "STRATA_HIP_GRAPH"        = "0"
    "STRATA_HIP_SAFE_CAP_MIB" = "$WddmVramCapMiB"
    "PAL_ALWAYS_RESIDENT"     = "1"
    "HIP_FORCE_DEV_KERNARG"   = "1"
}

if ($Preset -eq "baseline") {
    $EnvMap["ROCBLAS_USE_HIPBLASLT"]        = "0"
    $EnvMap["STRATA_GEMMA4_KV_RING"]        = "0"
    $EnvMap["STRATA_GEMMA4_RDNA3_FA"]       = "0"
    $EnvMap["STRATA_GEMMA4_MOE_RDNA3"]      = "0"
    $EnvMap["STRATA_GEMMA4_MOE_DUAL_STREAM"] = "0"
    $EnvMap["STRATA_GEMMA4_MOE_NT_MALL"]    = "0"
    $EnvMap["STRATA_GEMMA4_PLE_FUSE"]       = "0"
    $EnvMap["STRATA_GEMMA4_MTP_OPT"]        = "0"
} else {
    $EnvMap["ROCBLAS_USE_HIPBLASLT"] = "1"
    if ($Ctx -ge 262144) {
        $EnvMap["STRATA_GEMMA4_KV_RING"] = "1"
    }
    if (-not [string]::IsNullOrWhiteSpace($HipblasltOverride)) {
        $EnvMap["HIPBLASLT_TUNING_OVERRIDE_FILE"] = $HipblasltOverride
    }
    # Avoid #26738 page fault when 26B-A4B offloads MoE experts to CPU
    if ($Variant -eq "26b-a4b" -and $HybridMoe) {
        $EnvMap["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    }
}

# ------------------------------------------------------------------------------
# Build Server Argv (Parity with SERVE-GEMMA4-RX7800XT-LINUX.sh)
# ------------------------------------------------------------------------------
$ServerArgs = @(
    "-m", $Model,
    "--host", $BindHost,
    "--port", "$Port",
    "-c", "$Ctx",
    "-np", "1",
    "--no-swa-full",
    "-ub", "512",
    "-ngl", "99",
    "-fa", "on",
    "--jinja",
    "--no-mmap",
    "-ctk", $KvNorm,
    "-ctv", $KvNorm,
    "--temp", $Temp,
    "--top-p", $TopP,
    "--top-k", $TopK,
    "--min-p", $MinP,
    "--repeat-penalty", $RepeatPen,
    "--dry-multiplier", "0"
)

if (-not [string]::IsNullOrWhiteSpace($Mmproj)) {
    $ServerArgs += @("--mmproj", $Mmproj)
    if ($NoMmprojOffload) {
        $ServerArgs += "--no-mmproj-offload"
    }
}

if ((-not $NoMtp) -and (-not [string]::IsNullOrWhiteSpace($DraftModel)) -and ($Preset -ne "baseline")) {
    $ServerArgs += @("--model-draft", $DraftModel, "--spec-type", "draft-mtp", "--spec-draft-n-max", "$Spec")
}

if ($Variant -eq "26b-a4b" -and $HybridMoe) {
    $ServerArgs += @("--fit", "off")
    if ($MoeCacheMib -gt 0) {
        $ServerArgs += @("--moe-cache-mib", "$MoeCacheMib", "--moe-cache-cpu-share", "0.90")
    } elseif ($NCpuMoe -gt 0) {
        $ServerArgs += @("--n-cpu-moe", "$NCpuMoe")
    } else {
        $ServerArgs += @("--n-cpu-moe", "18")
    }
}

function Disable-ProcessEcoQos {
    param([System.Diagnostics.Process]$TargetProcess)

    if (-not ([System.Management.Automation.PSTypeName]"StrataWin11EcoQos").Type) {
        $csharp = @"
using System;
using System.Runtime.InteropServices;

public static class StrataWin11EcoQos {
    private const int ProcessPowerThrottling = 4;
    private const uint PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1;
    private const uint PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1;

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_POWER_THROTTLING_STATE {
        public uint Version;
        public uint ControlMask;
        public uint StateMask;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetProcessInformation(
        IntPtr hProcess,
        int ProcessInformationClass,
        ref PROCESS_POWER_THROTTLING_STATE ProcessInformation,
        int ProcessInformationSize
    );

    public static bool DisableEcoQos(IntPtr handle) {
        PROCESS_POWER_THROTTLING_STATE state = new PROCESS_POWER_THROTTLING_STATE();
        state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        state.StateMask = 0; // Explicitly turn OFF EcoQoS throttling
        return SetProcessInformation(handle, ProcessPowerThrottling, ref state, Marshal.SizeOf(typeof(PROCESS_POWER_THROTTLING_STATE)));
    }
}
"@
        Add-Type -TypeDefinition $csharp -Language CSharp -ErrorAction Stop
    }

    $TargetProcess.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
    $ok = [StrataWin11EcoQos]::DisableEcoQos($TargetProcess.Handle)
    return $ok
}

$hybridFlagInt = 0
if ($HybridMoe) { $hybridFlagInt = 1 }
$ecoQosLabel = "OFF (High priority + ProcessPowerThrottling disabled)"
if ($NoEcoQosOff) { $ecoQosLabel = "OS default (-NoEcoQosOff)" }

Write-Host "=== Gemma 4 RX 7800 XT Windows 11 ROCm 10.2.0 Server ===" -ForegroundColor Cyan
Write-Host ("  Variant   : {0} (preset={1}, hybrid_moe={2})" -f $Variant, $Preset, $hybridFlagInt)
Write-Host ("  WDDM Caps : VRAM <= {0:F2} GiB ({1} MiB) | RAM <= {2:F2} GiB | strict 0-SSD (--no-mmap)" -f $WddmVramCapGiB, $WddmVramCapMiB, $WddmRamCapGiB)
Write-Host ("  Context   : {0} tokens | KV: {1} | SWA: bounded (--no-swa-full, -np 1, -ub 512)" -f $Ctx, $KvNorm)
Write-Host ("  Sampling  : temp={0}, top_p={1}, top_k={2}, min_p={3}, repeat={4}, DRY=0" -f $Temp, $TopP, $TopK, $MinP, $RepeatPen)
Write-Host ("  Win11 OS  : EcoQoS={0} | PinZen5Cores={1}" -f $ecoQosLabel, ([bool]$PinZen5Cores))
Write-Host "  Contract  : final_logit_softcapping=30.0, attn_scale=1.0, <|channel>thought, D=512 Q4_0/K8V4 forbidden"
Write-Host ("  Endpoint  : http://{0}:{1}/v1" -f $BindHost, $Port)

if ($DryRun) {
    Write-Host "[DRY-RUN] Unset Environment Variables:" -ForegroundColor Yellow
    foreach ($u in $UnsetVars) {
        Write-Host ("  Remove-Item Env:{0} -ErrorAction SilentlyContinue" -f $u)
    }
    Write-Host "[DRY-RUN] Process Environment Variables:" -ForegroundColor Yellow
    foreach ($k in $EnvMap.Keys) {
        Write-Host ("  `$env:{0}=`"{1}`"" -f $k, $EnvMap[$k])
    }
    Write-Host ("[DRY-RUN] Command: & {0} {1}" -f $ServerBin, ($ServerArgs -join " ")) -ForegroundColor Green
    exit 0
}

foreach ($k in $EnvMap.Keys) {
    [Environment]::SetEnvironmentVariable($k, [string]$EnvMap[$k], "Process")
}

$proc = Start-Process -FilePath $ServerBin -ArgumentList $ServerArgs -NoNewWindow -PassThru

if (-not $NoEcoQosOff) {
    try {
        $ecoOk = Disable-ProcessEcoQos -TargetProcess $proc
        Write-Host ("  [Win11] EcoQoS disabled (SetProcessInformation={0}, Priority=High, PID={1})" -f $ecoOk, $proc.Id) -ForegroundColor Green
    } catch {
        Write-Warning ("Could not disable EcoQoS on PID {0}: {1}" -f $proc.Id, $_.Exception.Message)
    }
}

if ($PinZen5Cores) {
    try {
        # Ryzen 7 9700X (8C/16T single CCD): 0x5554 = 7 physical cores (Core 0 reserved for HIP/WDDM/DWM)
        $proc.ProcessorAffinity = [IntPtr]0x5554
        Write-Host ("  [Win11] Pinned PID {0} to Ryzen 7 9700X physical cores 1-7 (mask 0x5554, Core 0 reserved for HIP/WDDM)." -f $proc.Id) -ForegroundColor Cyan
    } catch {
        Write-Warning ("Could not set ProcessorAffinity on PID {0}: {1}" -f $proc.Id, $_.Exception.Message)
    }
}

$proc.WaitForExit()
exit $proc.ExitCode
