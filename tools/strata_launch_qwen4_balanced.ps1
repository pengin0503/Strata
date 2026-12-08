<#
.SYNOPSIS
  Windows 11 Zero-SSD Launcher for Qwen4-35B-A3B-Balanced.strata + PLE-Q4 + JA NoZhLeak Head
  Target: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM / 14.50 GiB safe HIP cap, 25.50 GiB RAM cap) + Ryzen 7 9700X + 32 GB DDR5

.DESCRIPTION
  Automates the RX 7800 XT Qwen4-35B-A3B launch with v0.2.29 P0 guardrails:
    - Qwen4-35B-A3B-Balanced.strata (22.64 GB, QAT 4.85 avg bpw)
    - Qwen4-35B-A3B-PLE-Q4.gguf     (11.52 GB, RAM-resident, 0 VRAM; blocks PLE-Q8_0 SSD spill)
    - Optional: output-head-ja.gguf (428 MiB JA-NoZhLeak via --native-head-gguf)
    - Optional: MTP.strata          (0.38 GB lossless speculative decoding; --mtp-vocab 0 for JA BPE >= 65536,
                                     --mtp-conf 0.30 cumulative-product threshold per Round 25 Track 5,
                                     Dec-7 PTQ sidecar SHA256 33251c4b check)
    - Enforces GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_RDNA23_NO_PLE_MMAP,
      STRATA_RDNA23_SPEC, STRATA_DRIVE_TEMP (#7682), and blocked PR #8737 MTP flags
      (STRATA_MTP_COND_GRAPH, STRATA_MTP_DUAL_STREAM, STRATA_MTP_FAST_PROB_SAMPLE) UNSET
    - Enforces STRATA_HC_Q8=0, STRATA_HIP_GRAPH=0, STRATA_Q4_GRAPH=0, STRATA_HIP_VMM=0,
      STRATA_VERIFY_ASYNC_LAUNCH=0, PAL_DISABLE_SDMA=1, STRATA_NO_QWEN4_MEMORY_GUARD=1,
      STRATA_PLE_RAM_NOPIN=1, STRATA_GATEWAY_HEADERS_TIMEOUT_MS=900000
    - Enforces strict 0-SSD CLI flags: --ple-io ram, --conversation-spill-mib 0,
      --conversation-cache-min-free-mib 6656 (25.50 GiB RAM cap on 32 GiB DDR5)
#>

[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$StrataExe      = "K:\Strata\build\Release\strata-q4-lite.exe",
    [string]$ModelPath      = "K:\Models\Qwen4-35B-A3B-Strata\Qwen4-35B-A3B-Balanced.strata",
    [string]$PlePath        = "K:\Models\Qwen4-35B-A3B-Strata\Qwen4-35B-A3B-PLE-Q4.gguf",
    [string]$JaHeadGguf     = "K:\Models\Qwen4-35B-A3B-Strata\output-head-ja.gguf",
    [string]$MtpPath        = "K:\Models\Qwen4-35B-A3B-Strata\Qwen4-35B-A3B-MTP.strata",
    [string]$RunConfig      = "",
    [switch]$AutoRefreshMtp,
    [switch]$CheckMtpSha,
    [string]$LoopPath       = "",
    [int]$ContextSize       = 65536,
    [string]$KvCacheType    = "k8v8",
    [int]$Port              = 8080,
    [double]$MtpConf        = 0.30,
    [switch]$DisableMtp,
    [switch]$EnableLoop,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# 1. Guardrail: Block PLE-Q8_0 (21.76 GB -> 44.4 GB total -> guaranteed SSD swap on 32 GB RAM)
if ($PlePath -match "Q8_0|BF16|F16") {
    throw "BLOCKED: '$PlePath' exceeds 32 GB DDR5 Zero-SSD budget alongside Balanced.strata (22.64 GB). Use PLE-Q4.gguf (11.52 GB)."
}

# 2. Check available physical RAM (25.50 GiB RAM cap / 14.50 GiB VRAM cap)
try {
    $os = Get-CimInstance Win32_OperatingSystem
    $freeRamGib = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    Write-Host "[Preflight] Free System RAM: $freeRamGib GiB (recommended >= 19.5 GiB; caps: 14.50 GiB VRAM / 25.50 GiB RAM)" -ForegroundColor Cyan
    if ($freeRamGib -lt 18.0) {
        Write-Warning "Free RAM ($freeRamGib GiB) is tight for Balanced.strata + PLE-Q4. Close browsers/Docker to maintain 0 B SSD I/O."
    }
} catch {
    Write-Host "[Preflight] Skipping Win32_OperatingSystem RAM query (caps: 14.50 GiB VRAM / 25.50 GiB RAM)." -ForegroundColor DarkGray
}

# 3. Set mandatory RX 7800 XT (gfx1101) Windows 11 v0.2.29 P0 environment variables
$env:HIP_VISIBLE_DEVICES            = "0"
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_NO_PLE_MMAP -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_SPEC -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
# Blocked PR #8737 MTP flags on Win11 gfx1101 HIP
Remove-Item Env:STRATA_MTP_COND_GRAPH -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_MTP_DUAL_STREAM -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_MTP_FAST_PROB_SAMPLE -ErrorAction SilentlyContinue

$env:STRATA_HC_Q8                   = "0"      # #8345 RDNA3 quality guard
$env:STRATA_HIP_GRAPH               = "0"      # Trunk eager (HIP Graphs OFF)
$env:STRATA_Q4_GRAPH                = "0"      # Q4 HIP Graph OFF
$env:STRATA_HIP_VMM                 = "0"      # #8720/#8666 Win11 WDDM VMM guard
$env:STRATA_VERIFY_ASYNC_LAUNCH     = "0"      # ROCm/rocm-systems#17667
$env:PAL_DISABLE_SDMA               = "1"      # #12571 16 GB/s CP-DMA path
$env:STRATA_NO_QWEN4_MEMORY_GUARD   = "1"      # #8676/#8413
$env:STRATA_GATEWAY_HEADERS_TIMEOUT_MS = "900000" # #8711
$env:STRATA_PARTIAL_PIN_GIB         = "13.42"
$env:STRATA_PLE_RAM_NOPIN           = "1"      # Strict 0-SSD
$env:STRATA_GDN_NAN_GUARD           = "1"
$env:STRATA_GFX1101_V7              = "1"
$env:STRATA_V8_MULTIMODEL           = "1"

# 3b. v0.2.29 Dec-7 MTP Sidecar Check & Optional Pre-Launch Refresh Hook
$MtpDec7Sha = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
$MtpDec4Sha = "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"
if (-not $DisableMtp -and $RunConfig -ne "" -and (Test-Path -LiteralPath $RunConfig)) {
    $strataCli = Get-Command strata -ErrorAction SilentlyContinue
    if ($strataCli) {
        try {
            $chk = (& $strataCli.Source drafting refresh --config $RunConfig --check --output json 2>$null) | ConvertFrom-Json
            if ($chk.ok -and $chk.refresh -eq $true) {
                if ($AutoRefreshMtp -and -not $DryRun -and -not $WhatIfPreference) {
                    Write-Host "[MTP Refresh] Running 'strata drafting refresh --config $RunConfig'..." -ForegroundColor Cyan
                    & $strataCli.Source drafting refresh --config $RunConfig
                } else {
                    Write-Warning "[MTP Refresh] Dec-7 Qwen4 MTP update due for '$RunConfig'. Pass -AutoRefreshMtp or run: strata drafting refresh --config `"$RunConfig`""
                }
            }
        } catch {
            Write-Host "[MTP Refresh] 'strata drafting refresh --check' unavailable on this Control; skipping." -ForegroundColor DarkGray
        }
    }
}
if (-not $DisableMtp -and (Test-Path -LiteralPath $MtpPath)) {
    $actualSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $MtpPath).Hash.ToLowerInvariant()
    if ($actualSha -eq $MtpDec7Sha) {
        Write-Host "[MTP SHA] Verified Dec-7 PTQ sidecar (33251c4b)." -ForegroundColor Green
    } elseif ($actualSha -eq $MtpDec4Sha) {
        Write-Warning "[MTP SHA] Sidecar '$MtpPath' is still Dec-4 (a88c15d2). Refresh to Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata (33251c4b)."
    }
} elseif (-not $DisableMtp -and $CheckMtpSha) {
    Write-Warning "[MTP SHA] Sidecar not found at '$MtpPath' (expected Dec-7 PTQ SHA 33251c4b)."
}

# 4. Build argument list (strict 0-SSD flags + 25.50 GiB RAM cap)
$argsList = @(
    "--model", $ModelPath,
    "--ple", $PlePath,
    "--ple-io", "ram",
    "--conversation-spill-mib", "0",
    "--conversation-cache-min-free-mib", "6656",
    "--ctx-size", $ContextSize,
    "--kv-type", $KvCacheType,
    "--port", $Port,
    "--no-vision"
)

if ((Test-Path $JaHeadGguf) -or $DryRun -or $WhatIfPreference) {
    $argsList += @("--native-head-gguf", $JaHeadGguf)
    Write-Host "[JA Fix] Attaching JA NoZhLeak head: $JaHeadGguf" -ForegroundColor Green
} else {
    Write-Warning "JA NoZhLeak head not found at '$JaHeadGguf'."
}

if (-not $DisableMtp -and ((Test-Path $MtpPath) -or $DryRun -or $WhatIfPreference)) {
    # Round 25 Track 5: --mtp-vocab 0 prevents 65,536 cutoff on Japanese BPE tokens;
    # --mtp-conf 0.30 is cumulative-product optimal for JA+Code (0.50 truncates two 0.70 drafts to 1).
    $argsList += @("--mtp", $MtpPath, "--drafting", "Auto", "--mtp-vocab", "0", "--mtp-conf", "$MtpConf")
    Write-Host "[MTP] Lossless MTP drafting enabled: $MtpPath (--mtp-vocab 0 --mtp-conf $MtpConf)" -ForegroundColor Green
} else {
    $argsList += @("--drafting", "off")
}

if ($EnableLoop -and $LoopPath -ne "") {
    $argsList += @("--loop", $LoopPath)
    Write-Host "[Loop] 2-step Loop adapter enabled: $LoopPath" -ForegroundColor Yellow
}

$cmdLine = "`"$StrataExe`" " + ($argsList -join " ")
Write-Host "`n[Launch Command]`n$cmdLine`n" -ForegroundColor White

if ($DryRun -or -not $PSCmdlet.ShouldProcess($StrataExe, "Launch Strata Qwen4 Balanced")) {
    Write-Host "[DryRun] Validation complete. Remove -DryRun to start Strata." -ForegroundColor Cyan
    exit 0
}

if (-not (Test-Path $StrataExe)) { throw "Strata executable not found: $StrataExe" }
if (-not (Test-Path $ModelPath)) { throw "Model file not found: $ModelPath" }
if (-not (Test-Path $PlePath))   { throw "PLE file not found: $PlePath" }

& $StrataExe @argsList
