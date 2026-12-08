<#
.SYNOPSIS
    Windows 11 + Adrenalin 26.11.2 + ROCm 10.2 (HIP 7.17.0) OS-Level Tuner
    for 34-35 GB Zero-SSD MoE Workloads on RX 7800 XT (gfx1101) + Ryzen 7 9700X + 32 GB DDR5.

.DESCRIPTION
    Idempotent Check / Apply / Rollback script grounded in Wave 11 research:
      1. HAGS OFF (HwSchMode = 1) - avoids RDNA 3 WDDM timeouts/paging stalls on headless compute
      2. WDDM TDR: TdrLevel = 3, TdrDelay = 60, TdrDdiDelay = 60 (NEVER TdrLevel = 0!)
      3. Windows Memory Compression OFF (Disable-MMAgent -mc) while keeping Pagefile ON
      4. SysMain (Superfetch) Disabled (and warns NEVER to run periodic Standby cleaners during mmap!)
      5. Environment hygiene check: GPU_MAX_HW_QUEUES UNSET (NEVER 1 [-38% 16K prefill] or 6 [TheRock #9306]),
         STRATA_HC_Q8=0 (#8345 RDNA3 quality guard), and STRATA_HIP_GRAPH=0 (trunk eager)
      6. Prints Ryzen 7 9700X physical-core affinity masks:
           - 0x5554 (7 physical cores, Core 0 reserved for HIP/WDDM/iGPU DWM)
           - 0x5555 (8 physical cores for prefill)
           - Priority: ABOVE_NORMAL (--prio 1) or HIGH (--prio 2), NEVER REALTIME

.EXAMPLE
    .\strata_win11_os_tune.ps1 -Mode Check
    .\strata_win11_os_tune.ps1 -Mode Apply
    .\strata_win11_os_tune.ps1 -Mode Rollback
#>
[CmdletBinding()]
param(
    [ValidateSet("Check", "Apply", "Rollback")]
    [string]$Mode = "Check"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$GfxPath = "HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers"

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-RegValueOrNull([string]$Path, [string]$Name) {
    try {
        $item = Get-ItemProperty -Path $Path -Name $Name -ErrorAction Stop
        return $item.$Name
    } catch {
        return $null
    }
}

function Show-Status {
    Write-Host "=== Strata Windows 11 + RX 7800 XT (gfx1101) + 9700X OS Audit ===" -ForegroundColor Cyan
    $hwSch = Get-RegValueOrNull $GfxPath "HwSchMode"
    $tdrLevel = Get-RegValueOrNull $GfxPath "TdrLevel"
    $tdrDelay = Get-RegValueOrNull $GfxPath "TdrDelay"
    $tdrDdi = Get-RegValueOrNull $GfxPath "TdrDdiDelay"
    $mm = Get-MMAgent
    $sysMain = Get-Service -Name "SysMain" -ErrorAction SilentlyContinue
    $hwQueues = $env:GPU_MAX_HW_QUEUES
    $hcQ8     = $env:STRATA_HC_Q8
    $hipGraph = $env:STRATA_HIP_GRAPH

    Write-Host ("HAGS (HwSchMode, target=1 OFF) : {0}" -f ($hwSch ?? "<default>"))
    Write-Host ("TdrLevel (target=3 Recover)    : {0}" -f ($tdrLevel ?? "<default 3>"))
    Write-Host ("TdrDelay (target=60s)          : {0}" -f ($tdrDelay ?? "<default 2s>"))
    Write-Host ("TdrDdiDelay (target=60s)       : {0}" -f ($tdrDdi ?? "<default 5s>"))
    Write-Host ("MemoryCompression (target=False): {0}" -f $mm.MemoryCompression)
    Write-Host ("SysMain (target=Disabled)      : {0} ({1})" -f $sysMain.Status, $sysMain.StartType)
    Write-Host ("GPU_MAX_HW_QUEUES (target=UNSET): {0}" -f ($(if ([string]::IsNullOrEmpty($hwQueues)) { "<UNSET (OK)>" } else { $hwQueues })))
    Write-Host ("STRATA_HC_Q8 (target=0, #8345) : {0}" -f ($hcQ8 ?? "<unset; MUST be 0>"))
    Write-Host ("STRATA_HIP_GRAPH (target=0)    : {0}" -f ($hipGraph ?? "<unset; MUST be 0>"))

    if (-not [string]::IsNullOrEmpty($hwQueues)) {
        Write-Warning "GPU_MAX_HW_QUEUES='$hwQueues' detected! Must be UNSET on gfx1101 (=1 degrades 16K prefill -38%; =6 triggers TheRock #9306 deadlocks). Run: Remove-Item Env:GPU_MAX_HW_QUEUES"
    }
    if ($hcQ8 -ne "0") {
        Write-Warning "STRATA_HC_Q8 is not '0' (current: '$hcQ8'). Enforce STRATA_HC_Q8=0 on RDNA3/gfx1101 (#8345 reasoning quality guard)."
    }
    if ($hipGraph -ne "0") {
        Write-Warning "STRATA_HIP_GRAPH is not '0' (current: '$hipGraph'). Enforce STRATA_HIP_GRAPH=0 (trunk eager) on RX 7800 XT."
    }

    Write-Host ""
    Write-Host "Ryzen 7 9700X Physical-Core Affinity Reference (Zen 5 Single-CCD ~64-70 GB/s FCLK cap):" -ForegroundColor Yellow
    Write-Host "  Decode (7 physical cores, Core 0 free for HIP/DWM): -t 7 -C 0x5554 --cpu-strict 1 --prio 2"
    Write-Host "  Prefill (8 physical cores, no SMT)                : -tb 8 -Cb 0x5555"
    Write-Host "  Pre-load RAM purge (ONCE before server start only): Sysinternals RAMMap -> Empty Standby List"
    Write-Host "  WARNING: Do NOT run periodic Standby cleaners (ISLC) during mmap MoE inference (breaks Zero-SSD!)."
}

if ($Mode -eq "Check") {
    Show-Status
    exit 0
}

if (-not (Test-IsAdmin)) {
    throw "Administrator privileges are required for -Mode $Mode. Re-run in elevated PowerShell."
}

if ($Mode -eq "Apply") {
    Write-Host "Applying Zero-SSD RX 7800 XT + 9700X Windows 11 tuning..." -ForegroundColor Green
    New-ItemProperty -Path $GfxPath -Name "HwSchMode"   -Value 1  -PropertyType DWord -Force | Out-Null
    New-ItemProperty -Path $GfxPath -Name "TdrLevel"    -Value 3  -PropertyType DWord -Force | Out-Null
    New-ItemProperty -Path $GfxPath -Name "TdrDelay"    -Value 60 -PropertyType DWord -Force | Out-Null
    New-ItemProperty -Path $GfxPath -Name "TdrDdiDelay" -Value 60 -PropertyType DWord -Force | Out-Null

    Disable-MMAgent -mc
    Stop-Service -Name "SysMain" -Force -ErrorAction SilentlyContinue
    Set-Service -Name "SysMain" -StartupType Disabled

    Write-Host "Applied successfully. Keep Windows Pagefile ENABLED (System-managed or 16-32 GB) and REBOOT." -ForegroundColor Green
    Show-Status
} elseif ($Mode -eq "Rollback") {
    Write-Host "Rolling back Windows 11 tuning to OS defaults..." -ForegroundColor Yellow
    Remove-ItemProperty -Path $GfxPath -Name "TdrDelay"    -ErrorAction SilentlyContinue
    Remove-ItemProperty -Path $GfxPath -Name "TdrDdiDelay" -ErrorAction SilentlyContinue
    New-ItemProperty -Path $GfxPath -Name "TdrLevel"  -Value 3 -PropertyType DWord -Force | Out-Null
    New-ItemProperty -Path $GfxPath -Name "HwSchMode" -Value 2 -PropertyType DWord -Force | Out-Null

    Enable-MMAgent -mc
    Set-Service -Name "SysMain" -StartupType Automatic
    Start-Service -Name "SysMain" -ErrorAction SilentlyContinue

    Write-Host "Rollback complete. REBOOT to restore defaults." -ForegroundColor Yellow
    Show-Status
}
