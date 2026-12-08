<#
.SYNOPSIS
    Windows 11 + Adrenalin 26.11.2 + ROCm 10.2 (HIP 7.17.0) OS-Level Tuner
    for 34-35 GB Zero-SSD MoE Workloads on RX 7800 XT (gfx1101) + Ryzen 7 9700X + 32 GB DDR5.

.DESCRIPTION
    Idempotent Check / Apply / Rollback script grounded in Wave 11 & v0.2.29 invariants:
      1. HAGS OFF (HwSchMode = 1) - avoids RDNA 3 WDDM timeouts/paging stalls on headless compute
      2. WDDM TDR: TdrLevel = 3, TdrDelay = 60, TdrDdiDelay = 60 (NEVER TdrLevel = 0!)
      3. Windows Memory Compression OFF (Disable-MMAgent -mc) while keeping Pagefile ON
      4. SysMain (Superfetch) Disabled (and warns NEVER to run periodic Standby cleaners during mmap!)
      5. v0.2.29 Environment hygiene audit:
           - UNSET: GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_RDNA23_NO_PLE_MMAP,
                    STRATA_RDNA23_SPEC, STRATA_DRIVE_TEMP (#7682), and blocked PR #8737 MTP flags
                    (STRATA_MTP_COND_GRAPH, STRATA_MTP_DUAL_STREAM, STRATA_MTP_FAST_PROB_SAMPLE)
           - SET:   STRATA_HC_Q8=0, STRATA_HIP_GRAPH=0, STRATA_Q4_GRAPH=0, STRATA_HIP_VMM=0,
                    STRATA_VERIFY_ASYNC_LAUNCH=0, PAL_DISABLE_SDMA=1, STRATA_NO_QWEN4_MEMORY_GUARD=1,
                    STRATA_PLE_RAM_NOPIN=1, STRATA_GATEWAY_HEADERS_TIMEOUT_MS=900000
      6. Strict 0-SSD & Cap Reference:
           - 14.50 GiB VRAM cap (14848 MiB) / 25.50 GiB RAM cap (--conversation-cache-min-free-mib 6656)
           - --ple-io ram --conversation-spill-mib 0
           - Dec-7 MTP PTQ sidecar SHA256: 33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248
      7. Prints Ryzen 7 9700X physical-core affinity masks:
           - 0x5554 (7 physical cores, Core 0 reserved for HIP/WDDM/iGPU DWM)
           - 0x5555 (8 physical cores for prefill)
           - Priority: ABOVE_NORMAL (--prio 1) or HIGH (--prio 2), NEVER REALTIME

.EXAMPLE
    .\strata_win11_os_tune.ps1 -Mode Check
    .\strata_win11_os_tune.ps1 -Mode Apply -DryRun
    .\strata_win11_os_tune.ps1 -Mode Apply -WhatIf
    .\strata_win11_os_tune.ps1 -Mode Rollback
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet("Check", "Apply", "Rollback")]
    [string]$Mode = "Check",
    [string]$MtpPath = "",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$GfxPath = "HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
$MtpDec7Sha = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
$MtpDec4Sha = "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"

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
    Write-Host "=== Strata Windows 11 + RX 7800 XT (gfx1101) + 9700X OS Audit (v0.2.29) ===" -ForegroundColor Cyan
    $hwSch = Get-RegValueOrNull $GfxPath "HwSchMode"
    $tdrLevel = Get-RegValueOrNull $GfxPath "TdrLevel"
    $tdrDelay = Get-RegValueOrNull $GfxPath "TdrDelay"
    $tdrDdi = Get-RegValueOrNull $GfxPath "TdrDdiDelay"
    $mm = Get-MMAgent
    $sysMain = Get-Service -Name "SysMain" -ErrorAction SilentlyContinue

    Write-Host ("HAGS (HwSchMode, target=1 OFF) : {0}" -f ($hwSch ?? "<default>"))
    Write-Host ("TdrLevel (target=3 Recover)    : {0}" -f ($tdrLevel ?? "<default 3>"))
    Write-Host ("TdrDelay (target=60s)          : {0}" -f ($tdrDelay ?? "<default 2s>"))
    Write-Host ("TdrDdiDelay (target=60s)       : {0}" -f ($tdrDdi ?? "<default 5s>"))
    Write-Host ("MemoryCompression (target=False): {0}" -f $mm.MemoryCompression)
    Write-Host ("SysMain (target=Disabled)      : {0} ({1})" -f $sysMain.Status, $sysMain.StartType)

    $mustBeUnset = @(
        "GPU_MAX_HW_QUEUES",
        "HSA_OVERRIDE_GFX_VERSION",
        "STRATA_RDNA23_NO_PLE_MMAP",
        "STRATA_RDNA23_SPEC",
        "STRATA_DRIVE_TEMP",
        "STRATA_MTP_COND_GRAPH",
        "STRATA_MTP_DUAL_STREAM",
        "STRATA_MTP_FAST_PROB_SAMPLE"
    )
    foreach ($k in $mustBeUnset) {
        $v = [Environment]::GetEnvironmentVariable($k, "Process")
        Write-Host ("{0,-32} (target=UNSET): {1}" -f $k, ($(if ([string]::IsNullOrEmpty($v)) { "<UNSET (OK)>" } else { $v })))
        if (-not [string]::IsNullOrEmpty($v)) {
            Write-Warning "$k='$v' detected! Must be UNSET on gfx1101 (v0.2.29 hard invariant). Run: Remove-Item Env:$k"
        }
    }

    $requiredEnv = [ordered]@{
        "STRATA_HC_Q8"                      = "0"
        "STRATA_HIP_GRAPH"                  = "0"
        "STRATA_Q4_GRAPH"                   = "0"
        "STRATA_HIP_VMM"                    = "0"
        "STRATA_VERIFY_ASYNC_LAUNCH"        = "0"
        "PAL_DISABLE_SDMA"                  = "1"
        "STRATA_NO_QWEN4_MEMORY_GUARD"      = "1"
        "STRATA_PLE_RAM_NOPIN"              = "1"
        "STRATA_GATEWAY_HEADERS_TIMEOUT_MS" = "900000"
    }
    foreach ($k in $requiredEnv.Keys) {
        $expected = $requiredEnv[$k]
        $actual = [Environment]::GetEnvironmentVariable($k, "Process")
        Write-Host ("{0,-32} (target={1}): {2}" -f $k, $expected, ($actual ?? "<unset; MUST be $expected>"))
        if ($actual -ne $expected) {
            Write-Warning "$k is not '$expected' (current: '$actual'). Enforce $k=$expected on RX 7800 XT (v0.2.29)."
        }
    }

    if ($MtpPath -ne "" -and (Test-Path -LiteralPath $MtpPath)) {
        $actualSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $MtpPath).Hash.ToLowerInvariant()
        if ($actualSha -eq $MtpDec7Sha) {
            Write-Host "[MTP SHA] Verified Dec-7 PTQ sidecar (33251c4b)." -ForegroundColor Green
        } elseif ($actualSha -eq $MtpDec4Sha) {
            Write-Warning "[MTP SHA] Sidecar '$MtpPath' is still Dec-4 (a88c15d2). Refresh to Dec-7 PTQ (33251c4b)."
        }
    }

    Write-Host ""
    Write-Host "Strict 0-SSD & Cap Invariants: 14.50 GiB VRAM cap (14848 MiB) | 25.50 GiB RAM cap (--conversation-cache-min-free-mib 6656) | --ple-io ram --conversation-spill-mib 0" -ForegroundColor Cyan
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

if ($DryRun -or $WhatIfPreference) {
    Write-Host "[DryRun] Mode=$Mode preview (no registry/service changes applied):" -ForegroundColor Yellow
    if ($Mode -eq "Apply") {
        Write-Host "  Would set $GfxPath : HwSchMode=1, TdrLevel=3, TdrDelay=60, TdrDdiDelay=60"
        Write-Host "  Would run: Disable-MMAgent -mc; Stop-Service SysMain; Set-Service SysMain -StartupType Disabled"
    } elseif ($Mode -eq "Rollback") {
        Write-Host "  Would remove TdrDelay, TdrDdiDelay and set TdrLevel=3, HwSchMode=2 under $GfxPath"
        Write-Host "  Would run: Enable-MMAgent -mc; Set-Service SysMain -StartupType Automatic; Start-Service SysMain"
    }
    exit 0
}

if (-not (Test-IsAdmin)) {
    throw "Administrator privileges are required for -Mode $Mode. Re-run in elevated PowerShell."
}

if ($Mode -eq "Apply") {
    if ($PSCmdlet.ShouldProcess($GfxPath, "Apply Zero-SSD RX 7800 XT + 9700X Windows 11 tuning")) {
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
    }
} elseif ($Mode -eq "Rollback") {
    if ($PSCmdlet.ShouldProcess($GfxPath, "Rollback Windows 11 tuning to OS defaults")) {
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
}
