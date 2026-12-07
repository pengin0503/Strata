#!/usr/bin/env pwsh
param(
    [string]$BaseUrl = 'http://127.0.0.1:8095',
    [string]$Arm = 'arm_a_strip_think',
    [switch]$KeepThink,
    [string]$ServerStderrLog = '',
    [switch]$UseHWiNFO,
    [double]$YenPerKwh = 31.0,
    [string]$OutDir = "bench-results\multiturn_20t_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Win11 WDDM invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HIP_GRAPH = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'

$ArgsList = @(
    (Join-Path $RepoRoot 'tools\bench_multiturn_20t.py'),
    '--base-url', $BaseUrl,
    '--arm', $Arm,
    '--yen-per-kwh', "$YenPerKwh",
    '--out-dir', $OutDir
)
if ($KeepThink) { $ArgsList += '--keep-think' }
if ($UseHWiNFO) { $ArgsList += '--use-hwinfo' }
if ($ServerStderrLog) { $ArgsList += @('--server-stderr', $ServerStderrLog) }

python @ArgsList
