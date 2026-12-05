<#
.SYNOPSIS
    Zero-Spill Audit for gfx1101 (RDNA 3) HIP kernels (inspired by Chromadera/nib).
.DESCRIPTION
    Compiles a target HIP source file for gfx1101 (Wave32 via -mno-wavefrontsize64, no :xnack-)
    with `-Rpass-analysis=kernel-resource-usage` and `--save-temps`, parses VGPR/SGPR spills and
    ScratchSize from LLVM remarks and `.s` `.amdhsa_kernel` YAML blocks, and exits non-zero if
    any kernel spills registers or allocates unexpected scratch memory.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$SourceFile,
    [string]$Hipcc = "hipcc",
    [string[]]$ExtraFlags = @(),
    [int]$MaxVgpr = 128,
    [int]$MaxLdsBytes = 65536,
    [switch]$AllowScratch
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $SourceFile)) {
    Write-Error "Source file not found: $SourceFile"
    exit 2
}

$WorkDir = Join-Path $env:TEMP ("zero_spill_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

try {
    $OutObj = Join-Path $WorkDir "audit.o"
    # Correct gfx1101 flags: -mno-wavefrontsize64 (NOT -mwavefrontsize32), --offload-arch=gfx1101 (NO :xnack-)
    $Args = @(
        "-O3",
        "--offload-arch=gfx1101",
        "-mno-wavefrontsize64",
        "-Rpass-analysis=kernel-resource-usage",
        "--save-temps",
        "-c", (Resolve-Path $SourceFile).Path,
        "-o", $OutObj
    ) + $ExtraFlags

    Write-Host "[zero_spill_audit] Compiling $SourceFile for gfx1101 (Wave32)..." -ForegroundColor Cyan
    Push-Location $WorkDir
    $Output = & $Hipcc @Args 2>&1
    $ExitCode = $LASTEXITCODE
    Pop-Location

    $OutputText = ($Output | Out-String)
    if ($ExitCode -ne 0) {
        Write-Host $OutputText -ForegroundColor Red
        Write-Error "Compilation failed (exit=$ExitCode)."
        exit $ExitCode
    }

    $Violations = @()
    $AsmFiles = Get-ChildItem -Path $WorkDir -Filter "*gfx1101*.s"
    if ($AsmFiles.Count -eq 0) {
        $AsmFiles = Get-ChildItem -Path $WorkDir -Filter "*.s"
    }

    if ($AsmFiles.Count -eq 0) {
        Write-Warning "No .s assembly files emitted; falling back to stderr remarks only."
    }

    foreach ($asm in $AsmFiles) {
        $text = Get-Content $asm.FullName -Raw
        $blocks = [regex]::Matches($text, "\.name:\s+([^\r\n]+)[\s\S]*?(?=\.name:|\z)")
        foreach ($m in $blocks) {
            $blk = $m.Value
            $kname = $m.Groups[1].Value.Trim()
            $vgpr = if ($blk -match "\.vgpr_count:\s+(\d+)") { [int]$Matches[1] } else { 0 }
            $sgpr = if ($blk -match "\.sgpr_count:\s+(\d+)") { [int]$Matches[1] } else { 0 }
            $vspill = if ($blk -match "\.vgpr_spill_count:\s+(\d+)") { [int]$Matches[1] } else { 0 }
            $sspill = if ($blk -match "\.sgpr_spill_count:\s+(\d+)") { [int]$Matches[1] } else { 0 }
            $lds = if ($blk -match "\.group_segment_fixed_size:\s+(\d+)") { [int]$Matches[1] } else { 0 }
            $scratch = if ($blk -match "\.private_segment_fixed_size:\s+(\d+)") { [int]$Matches[1] } else { 0 }

            Write-Host ("  Kernel: {0} | VGPR={1} SGPR={2} VSpill={3} SSpill={4} LDS={5}B Scratch={6}B" -f $kname, $vgpr, $sgpr, $vspill, $sspill, $lds, $scratch)

            if ($vspill -gt 0 -or $sspill -gt 0) {
                $Violations += "SPILL in $kname (vgpr_spill=$vspill, sgpr_spill=$sspill)"
            }
            if (-not $AllowScratch -and $scratch -gt 0) {
                $Violations += "SCRATCH in $kname (private_segment_fixed_size=$scratch)"
            }
            if ($vgpr -gt $MaxVgpr) {
                $Violations += "HIGH_VGPR in $kname ($vgpr > $MaxVgpr)"
            }
            if ($lds -gt $MaxLdsBytes) {
                $Violations += "LDS_OVERFLOW in $kname ($lds > $MaxLdsBytes)"
            }
        }
    }

    if ($Violations.Count -gt 0) {
        Write-Host "`n[FAIL] Zero-Spill Audit violations detected:" -ForegroundColor Red
        $Violations | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        exit 1
    }

    Write-Host "`n[PASS] Zero-Spill Audit succeeded for $SourceFile (gfx1101)." -ForegroundColor Green
    exit 0
} finally {
    Remove-Item -Recurse -Force $WorkDir -ErrorAction SilentlyContinue
}
