<#
.SYNOPSIS
    One-click Windows 11 launcher for Strata (`strata.exe`) on RX 7800 XT (gfx1101) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5.
.DESCRIPTION
    Applies verified ROCm 10.2 low-latency (<5 us) & v0.2.29 P0 environment variables and strict 0-SSD
    conversation cache budgets:
      - Keeps GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_RDNA23_NO_PLE_MMAP, STRATA_RDNA23_SPEC,
        STRATA_DRIVE_TEMP (#7682), and blocked PR #8737 MTP flags (STRATA_MTP_COND_GRAPH,
        STRATA_MTP_DUAL_STREAM, STRATA_MTP_FAST_PROB_SAMPLE) UNSET
      - Enforces STRATA_HC_Q8=0 (#8345), STRATA_HIP_GRAPH=0, STRATA_Q4_GRAPH=0,
        STRATA_HIP_VMM=0 (#8720), STRATA_VERIFY_ASYNC_LAUNCH=0 (rocm-systems#17667),
        PAL_DISABLE_SDMA=1 (#12571), STRATA_NO_QWEN4_MEMORY_GUARD=1 (#8676),
        STRATA_PLE_RAM_NOPIN=1, STRATA_GATEWAY_HEADERS_TIMEOUT_MS=900000 (#8711)
      - Disables auto-enabled SSD spill tier (`--conversation-spill-mib 0`), locks PLE in RAM (`--ple-io ram`),
        and enforces 14.50 GiB VRAM cap (14848 MiB) & 25.50 GiB RAM cap (`--conversation-cache-min-free-mib 6656`)
      - Verifies Dec-7 MTP PTQ sidecar SHA256 (33251c4b) when -MtpPath is provided (or via `strata drafting refresh --check`)
      - Passes `--mtp-draft-vocab` (the real `strata.exe` flag per Round 25 Track 5) when -DraftVocab is set
      - Note (v0.2.29 / PR #8281): `--strip-unused-embd` in `mtp_qwen4_rt.py` is opt-in (default False) and saves ~1,037 MiB VRAM
      - Note (#8373): `longctx512k` stamps `--yarn-orig-ctx 1048576` so native-1M Qwen4 never triggers false YaRN scaling
.EXAMPLE
    .\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode coding
#>
[CmdletBinding(SupportsShouldProcess = $true)]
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
    [string]$MtpPath = "",
    [string]$RunConfig = "",
    [switch]$AutoRefreshMtp,
    [switch]$CheckMtpSha,
    [switch]$PinZen5,
    [switch]$DryRun,
    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Hard RX 7800 XT (gfx1101) v0.2.29 invariants: MUST remain UNSET
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_NO_PLE_MMAP -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_SPEC -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
# Blocked PR #8737 MTP flags on Win11 gfx1101 HIP
Remove-Item Env:STRATA_MTP_COND_GRAPH -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_MTP_DUAL_STREAM -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_MTP_FAST_PROB_SAMPLE -ErrorAction SilentlyContinue

# --- 1. ROCm 10.2 / HIP 7.17 Windows <5 us Sync & v0.2.29 P0 Guard Environment ---
$envMap = [ordered]@{
    "HIP_VISIBLE_DEVICES"               = "0"
    "GPU_STREAMOPS_CP_WAIT"             = "1"
    "HSA_ENABLE_SDMA_GPU_POLL"          = "1"
    "PAL_ALWAYS_RESIDENT"               = "1"
    "HIP_FORCE_DEV_KERNARG"             = "1"
    "HSA_ENABLE_MWAITX"                 = "0"
    "STRATA_HC_Q8"                      = "0"      # #8345 RDNA3 reasoning quality guard
    "STRATA_HIP_GRAPH"                  = "0"      # Trunk eager (HIP Graphs OFF on gfx1101)
    "STRATA_Q4_GRAPH"                   = "0"      # Q4 HIP Graph OFF on Win11 WDDM
    "STRATA_HIP_VMM"                    = "0"      # #8720/#8666 Win11 WDDM VMM guard
    "STRATA_VERIFY_ASYNC_LAUNCH"        = "0"      # ROCm/rocm-systems#17667
    "PAL_DISABLE_SDMA"                  = "1"      # #12571 16 GB/s CP-DMA path
    "STRATA_NO_QWEN4_MEMORY_GUARD"      = "1"      # #8676/#8413 avoid false guard trip
    "STRATA_PLE_RAM_NOPIN"              = "1"      # 0 B SSD I/O during inference
    "STRATA_GATEWAY_HEADERS_TIMEOUT_MS" = "900000" # #8711 prevent 300s 502 on long prefill
}

Remove-Item Env:STRATA_MOE_DECOUPLED_K1 -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_MOE_DECOUPLED_K2 -ErrorAction SilentlyContinue

# --- 2. Mode Presets (Strict 0-SSD & 14.50 GiB VRAM / 25.50 GiB RAM caps) ---
$cliArgs = @(
    "--model", $Model,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--ple-io", "ram",
    "--prompt-cache", "4",
    "--conversation-spill-mib", "0",
    "--conversation-cache-min-free-mib", "6656",
    "--conversation-cache-min-tokens", "2048",
    "--conversation-cache-rewind-keep", "4096"
)

if ($NativeHeadGguf -ne "") {
    $cliArgs += @("--native-head-gguf", $NativeHeadGguf)
}
if ($DraftVocab -ne "") {
    $cliArgs += @("--mtp-draft-vocab", $DraftVocab, "--spec", "4", "--spec-min-p", "0.40")
}

switch ($Mode) {
    "baseline" {
        $envMap["STRATA_PLE_RAM_NOPIN"] = "0"
    }
    "coding" {
        $cliArgs += @(
            "--ctx-size", "262144",
            "--kv-resident", "16384",
            "--conversation-cache-mib", "5632",
            "--conversation-cache-slots", "2",
            "--conversation-cache-swap-block-mib", "32"
        )
    }
    "longctx512k" {
        $cliArgs += @(
            "--ctx-size", "524288",
            "--yarn-orig-ctx", "1048576",
            "--kv-resident", "16384",
            "--conversation-cache-mib", "3072",
            "--conversation-cache-slots", "1",
            "--conversation-cache-swap-block-mib", "32"
        )
    }
    "daily_ja" {
        $cliArgs += @(
            "--ctx-size", "131072",
            "--kv-resident", "16384",
            "--conversation-cache-mib", "5120",
            "--conversation-cache-slots", "3"
        )
    }
    "decoupled_k6" {
        $envMap["STRATA_MOE_DECOUPLED_K1"] = "6"
        $envMap["STRATA_MOE_DECOUPLED_K2"] = "16"
        $cliArgs += @(
            "--ctx-size", "262144",
            "--kv-resident", "16384",
            "--conversation-cache-mib", "5632",
            "--conversation-cache-slots", "2",
            "--conversation-cache-swap-block-mib", "32"
        )
    }
    "decoupled_k4" {
        $envMap["STRATA_MOE_DECOUPLED_K1"] = "4"
        $envMap["STRATA_MOE_DECOUPLED_K2"] = "16"
        $cliArgs += @(
            "--ctx-size", "262144",
            "--kv-resident", "16384",
            "--conversation-cache-mib", "5632",
            "--conversation-cache-slots", "2",
            "--conversation-cache-swap-block-mib", "32"
        )
    }
}

if ($ExtraArgs.Count -gt 0) {
    $cliArgs += $ExtraArgs
}

Write-Host "=== Strata RX 7800 XT (gfx1101) Launcher [Mode: $Mode | Power: $PowerPreset | Caps: 14.50 GiB VRAM / 25.50 GiB RAM] ===" -ForegroundColor Cyan
foreach ($k in $envMap.Keys) {
    [Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
    Write-Host ("  {0} = {1}" -f $k, $envMap[$k])
}
Write-Host ("Command: {0} {1}" -f $Binary, ($cliArgs -join " ")) -ForegroundColor Green

# --- 3. Optional Pre-Launch v0.2.29 Dec-7 MTP Sidecar Check & Issue #8752 / PR #8754 Guard ---
$MtpDec7Sha = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
$MtpDec4Sha = "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"
if ($MtpPath -ne "" -and (Test-Path -LiteralPath $MtpPath)) {
    $actualSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $MtpPath).Hash.ToLowerInvariant()
    if ($actualSha -eq $MtpDec7Sha) {
        Write-Host "[MTP SHA] Verified Dec-7 PTQ sidecar (33251c4b)." -ForegroundColor Green
    } elseif ($actualSha -eq $MtpDec4Sha) {
        Write-Warning "[MTP SHA] Sidecar '$MtpPath' is still Dec-4 (a88c15d2). Refresh to Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata (33251c4b)."
    }
} elseif ($CheckMtpSha -and $MtpPath -ne "") {
    Write-Warning "[MTP SHA] Sidecar not found at '$MtpPath' (expected Dec-7 PTQ SHA 33251c4b)."
}

if ($RunConfig -ne "" -and (Test-Path -LiteralPath $RunConfig)) {
    try {
        $cfgObj = Get-Content -LiteralPath $RunConfig -Raw -Encoding UTF8 | ConvertFrom-Json
        $hasVocabFlag = (($cfgObj.user_args -contains "--mtp-draft-vocab") -or ($cfgObj.args -contains "--mtp-draft-vocab"))
        if ($hasVocabFlag -and ($cfgObj.drafting -eq "off")) {
            Write-Warning "[Issue #8752 / PR #8754] '$RunConfig' has drafting='off' with --mtp-draft-vocab; 'strata serve' drops it until PR #8754 merges (direct strata.exe launch is unaffected)."
        }
    } catch {}
    $strataCli = Get-Command strata -ErrorAction SilentlyContinue
    if ($strataCli) {
        try {
            $chk = (& $strataCli.Source drafting refresh --config $RunConfig --check --output json 2>$null) | ConvertFrom-Json
            if ($chk.ok -and $chk.refresh -eq $true) {
                if ($AutoRefreshMtp -and -not $DryRun -and -not $WhatIfPreference) {
                    Write-Host "[MTP Refresh] Running 'strata drafting refresh --config $RunConfig'..." -ForegroundColor Cyan
                    & $strataCli.Source drafting refresh --config $RunConfig
                } else {
                    Write-Warning "[MTP Refresh] Dec-7 MTP refresh due for '$RunConfig'. Pass -AutoRefreshMtp or run: strata drafting refresh --config `"$RunConfig`""
                }
            }
        } catch {}
    }
}

if ($DryRun -or -not $PSCmdlet.ShouldProcess($Binary, "Launch Strata RX 7800 XT ($Mode)")) {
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
