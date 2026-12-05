<#
.SYNOPSIS
    End-to-end Windows 11 RX 7800 XT (gfx1101) v7.0 build, Zero-Spill audit, Quality Gate, and Phase X proxy runner.
.EXAMPLE
    .\tools\run_v7_e2e_win11.ps1 -RepoRoot K:\Strata -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode coding
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = "K:\Strata",
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [ValidateSet("coding", "longctx512k", "daily_ja", "decoupled_k6", "decoupled_k4")]
    [string]$Mode = "coding",
    [int]$ServerPort = 8080,
    [int]$ProxyPort = 8081,
    [switch]$SkipBuild,
    [switch]$RunNeedle,
    [switch]$StartProxy
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Push-Location $RepoRoot
try {
    if (-not $SkipBuild) {
        Write-Host "[1/4] Building Strata (Release, gfx1101)..." -ForegroundColor Cyan
        cmake --build build --config Release --parallel 8
        if ($LASTEXITCODE -ne 0) { throw "CMake build failed." }

        if (Test-Path .\tools\zero_spill_audit.ps1) {
            Write-Host "[2/4] Running gfx1101 Zero-Spill Audit..." -ForegroundColor Cyan
            & .\tools\zero_spill_audit.ps1 -BuildDir .\build
        }
    }

    $binary = Join-Path $RepoRoot "build\Release\strata-serve.exe"
    if (-not (Test-Path $binary)) {
        throw "strata-serve.exe not found at $binary"
    }

    Write-Host "[3/4] Launching Strata RX 7800 XT (Mode=$Mode, Port=$ServerPort, STRATA_GFX1101_V7=1)..." -ForegroundColor Cyan
    $env:STRATA_GFX1101_V7 = "1"
    $serverJob = Start-Job -ScriptBlock {
        param($root, $bin, $mdl, $m, $port)
        Set-Location $root
        & .\tools\strata_launch_rx7800xt.ps1 -Binary $bin -Model $mdl -Mode $m -Port $port -PinZen5
    } -ArgumentList $RepoRoot, $binary, $Model, $Mode, $ServerPort

    Write-Host "Waiting for http://127.0.0.1:$ServerPort/v1/models ..." -ForegroundColor Gray
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$ServerPort/v1/models" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) { $ready = $true; break }
        } catch {}
        Start-Sleep -Seconds 2
    }
    if (-not $ready) {
        Stop-Job $serverJob -ErrorAction SilentlyContinue
        throw "Strata server did not become ready within 180s."
    }

    if ($RunNeedle -and (Test-Path .\tools\quality_gate_runner.py)) {
        Write-Host "[4/4] Running 128K/256K Needle Quality Gate..." -ForegroundColor Cyan
        python .\tools\quality_gate_runner.py needle --endpoint "http://127.0.0.1:$ServerPort/v1/chat/completions" --ctx-k 128 --ctx-k 256
    }

    if ($StartProxy -and (Test-Path .\tools\phase_x_thinking_proxy.py)) {
        Write-Host "Starting Phase X Thinking Proxy on http://127.0.0.1:$ProxyPort ..." -ForegroundColor Green
        python .\tools\phase_x_thinking_proxy.py --upstream "http://127.0.0.1:$ServerPort" --port $ProxyPort
    } else {
        Write-Host "Strata is running on http://127.0.0.1:$ServerPort (Job ID: $($serverJob.Id))." -ForegroundColor Green
    }
} finally {
    Pop-Location
}
