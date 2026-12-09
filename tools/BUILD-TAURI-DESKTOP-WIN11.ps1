#requires -Version 5.1
<#
.SYNOPSIS
  One-command local build script for Strata Tauri Native Desktop App (.exe / NSIS / MSI) on Windows 11.
.DESCRIPTION
  Verifies Node.js, Rust/Cargo, and MSVC Build Tools, builds the React/TypeScript host UI
  in app/host, and bundles the Tauri native executable in app/desktop/src-tauri.
  Does NOT open a browser tab; outputs a standalone native Windows executable.
#>
[CmdletBinding()]
param(
  [switch]$SkipFrontendInstall,
  [switch]$CheckOnly,
  [ValidateSet("nsis", "msi", "all")]
  [string]$Bundles = "nsis"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$HostDir = Join-Path $RepoRoot "app\host"
$DesktopDir = Join-Path $RepoRoot "app\desktop"

Write-Host "[strata-desktop-win11] Repo root: $RepoRoot" -ForegroundColor Cyan

foreach ($cmd in @("node", "npm", "cargo", "rustc")) {
  if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
    throw "Required toolchain command '$cmd' was not found in PATH. Install Node.js LTS and Rust (rustup) first."
  }
}

$hasMsvc = [bool](Get-Command cl.exe -ErrorAction SilentlyContinue)
if (-not $hasMsvc) {
  $pf86 = ${env:ProgramFiles(x86)}
  if (-not [string]::IsNullOrWhiteSpace($pf86)) {
    $vswhere = Join-Path $pf86 "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
      $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
      $hasMsvc = -not [string]::IsNullOrWhiteSpace($vsPath)
    }
  }
}
if (-not $hasMsvc) {
  throw "MSVC C++ Build Tools were not detected. Install Visual Studio Build Tools ('Desktop development with C++') before running Tauri build."
}

Write-Host "[strata-desktop-win11] Node: $(node -v) | Rust: $(rustc --version) | MSVC: OK"

if ($CheckOnly) {
  Write-Host "[strata-desktop-win11] -CheckOnly preflight passed." -ForegroundColor Green
  return
}

Push-Location $HostDir
try {
  if (-not $SkipFrontendInstall) {
    Write-Host "[strata-desktop-win11] Installing app/host dependencies..." -ForegroundColor Yellow
    npm ci
  }
  Write-Host "[strata-desktop-win11] Building app/host frontend bundle..." -ForegroundColor Yellow
  npm run build
} finally {
  Pop-Location
}

Push-Location $DesktopDir
try {
  $bundleArgs = @()
  if ($Bundles -ne "all") {
    $bundleArgs = @("--bundles", $Bundles)
  }

  Write-Host "[strata-desktop-win11] Building Tauri native desktop app ($Bundles)..." -ForegroundColor Green
  if (Test-Path (Join-Path $DesktopDir "package.json")) {
    npm ci
    npx tauri build @bundleArgs
  } else {
    cargo tauri build @bundleArgs
  }

  $releaseDir = Join-Path $DesktopDir "src-tauri\target\release"
  $bundleDir = Join-Path $releaseDir "bundle"
  Write-Host "[strata-desktop-win11] Build complete!" -ForegroundColor Cyan
  Write-Host "  Native binary dir : $releaseDir"
  Write-Host "  Installer bundles : $bundleDir"
} finally {
  Pop-Location
}
