<#
.SYNOPSIS
    Unified Windows 11 Launcher for Qwen4-35B-A3B-Balanced.strata in Strata Desktop App
    (Stock-Clocked RX 7800 XT gfx1101 + Ryzen 7 9700X + 32 GB DDR5, Zero-SSD 0 B spill).

.EXAMPLE
    .\LAUNCH-QWEN4-BALANCED.ps1
    .\LAUNCH-QWEN4-BALANCED.ps1 -WithPlamoSidecar -EnableAmdHardening
    .\LAUNCH-QWEN4-BALANCED.ps1 -LoopMode -LoopPasses 3 -EnableAmdHardening
#>
[CmdletBinding()]
param(
    [switch]$WithPlamoSidecar,
    [switch]$LoopMode,
    [ValidateSet(2, 3)]
    [int]$LoopPasses = 3,
    [switch]$EnableAmdHardening,
    [ValidateSet(65536, 131072)]
    [int]$MaxContext = 131072,
    [ValidateSet("int8", "k8v4")]
    [string]$KvFormat = "int8",
    [string]$ConfigSrc = "K:\Strata\strata-qwen4-balanced.template.json",
    [string]$ModelDir = "K:\Models\Qwen4-35B-A3B-Balanced",
    [string]$PlamoDir = "K:\Models\plamo-3-translate-2b"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$AppInstall = Join-Path $env:LOCALAPPDATA "Strata\install"
$ConfigDst  = Join-Path $AppInstall "strata-qwen4-balanced.json"

$cfg = Get-Content $ConfigSrc -Raw | ConvertFrom-Json

$cfg.env.GPU_MAX_HW_QUEUES = "1"
$cfg.env.STRATA_QWEN4_JA_PROXY = if ($WithPlamoSidecar) { "1" } else { "0" }
if ($EnableAmdHardening) {
    $cfg.env.STRATA_Q4_KV_KEEP_MAPPED     = "1"
    $cfg.env.STRATA_Q4_WDDM_DXGI_BUDGET   = "1"
    $cfg.env.STRATA_Q4_STRICT_VISION_GATE = "1"
    $cfg.env.STRATA_Q4_VISION_COMPAT      = "1"
    $cfg.env.STRATA_Q4_PRESERVE_USER_SPEC = "1"
}

$workers = if ($WithPlamoSidecar) { "5" } else { "7" }
foreach ($arrName in @("args", "user_args")) {
    $list = [System.Collections.Generic.List[string]]::new([string[]]$cfg.$arrName)
    $idx = $list.IndexOf("--pool-workers")
    if ($idx -ge 0) { $list[$idx + 1] = $workers }
    $ctxIdx = $list.IndexOf("--max-context")
    if ($ctxIdx -ge 0) { $list[$ctxIdx + 1] = "$MaxContext" }
    $kvIdx = $list.IndexOf("--kv")
    if ($kvIdx -ge 0) { $list[$kvIdx + 1] = $KvFormat }
    $cfg.$arrName = $list.ToArray()
}

if ($LoopMode) {
    $argsList = [System.Collections.Generic.List[string]]::new([string[]]$cfg.args)
    foreach ($flag in @("--mtp", "--spec", "--spec-min-p")) {
        $i = $argsList.IndexOf($flag)
        if ($i -ge 0) { $argsList.RemoveRange($i, 2) }
    }
    $loopWeight = if ($LoopPasses -eq 3) { "4.2" } else { "3.5" }
    $loopFlags = @(
        "--loop-adapter", (Join-Path $ModelDir "ckpt_best_alesha_v3.safetensors"),
        "--loop-passes", "$LoopPasses",
        "--loop-expert-weight", $loopWeight
    )
    $argsList.AddRange([string[]]$loopFlags)
    $cfg.args = $argsList.ToArray()
    $cfg.user_args = @($cfg.user_args) + $loopFlags
}

New-Item -ItemType Directory -Force -Path $AppInstall | Out-Null
$cfg | ConvertTo-Json -Depth 6 | Set-Content -Path $ConfigDst -Encoding UTF8
Write-Host "Wrote Desktop App config -> $ConfigDst" -ForegroundColor Green

if ($WithPlamoSidecar) {
    $llamaExe  = "K:\tools\llama.cpp\llama-server.exe"
    $plamoGguf = Join-Path $PlamoDir "plamo-3-translate-2b-Q4_K_M.gguf"
    $llamaArgs = @(
        "-m", $plamoGguf,
        "--alias", "plamo-3-translate",
        "--host", "127.0.0.1", "--port", "8096",
        "-ngl", "0", "--fit", "off", "--no-mmap",
        "-t", "2", "-tb", "2",
        "-c", "2048", "-np", "1",
        "--cache-prompt", "--cache-ram", "0",
        "--no-jinja",
        "--temp", "0", "--top-p", "1.0", "--min-p", "0.0", "--top-k", "0", "--repeat-penalty", "1.0",
        "--poll", "0", "--prio", "-1"
    )
    $plamoProc = Start-Process -FilePath $llamaExe -ArgumentList $llamaArgs -WindowStyle Minimized -PassThru
    $plamoProc.ProcessorAffinity = [IntPtr]0x5000
    Write-Host "Started PLaMo 3 CPU sidecar (PID=$($plamoProc.Id), Affinity=0x5000 Cores 6-7)" -ForegroundColor Cyan
}

$StrataApp = Join-Path $env:LOCALAPPDATA "Programs\Strata\Strata.exe"
if (Test-Path $StrataApp) {
    Start-Process -FilePath $StrataApp
    Write-Host "Launched Strata Desktop App. Reminder: do NOT click Save in per-model GUI settings (Issue #6244)." -ForegroundColor Yellow
} else {
    Write-Warning "Strata Desktop App not found at $StrataApp; config is ready for manual launch."
}
