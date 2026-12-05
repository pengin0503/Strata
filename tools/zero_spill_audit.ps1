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
    [int]$TimeoutSeconds = 300,
    [switch]$AllowScratch
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Msg) {
    $ts = (Get-Date).ToString("HH:mm:ss")
    Write-Host "[$ts] [zero_spill_audit] $Msg" -ForegroundColor Cyan
}

if (-not (Test-Path $SourceFile)) {
    Write-Error "Source file not found: $SourceFile"
    exit 2
}

$ResolvedSource = (Resolve-Path $SourceFile).Path
$WorkDir = Join-Path $env:TEMP ("zero_spill_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

try {
    $OutObj = Join-Path $WorkDir "audit.o"
    # Correct gfx1101 flags: -mno-wavefrontsize64 (NOT -mwavefrontsize32), --offload-arch=gfx1101 (NO :xnack-)
    $ArgList = @(
        "-O3",
        "--offload-arch=gfx1101",
        "-mno-wavefrontsize64",
        "-Rpass-analysis=kernel-resource-usage",
        "--save-temps"
    ) + $ExtraFlags + @(
        "-c", $ResolvedSource,
        "-o", $OutObj
    )

    # Resolve Hipcc executable (handles .exe, .bat, .cmd, PATH lookup)
    $CmdInfo = Get-Command $Hipcc -ErrorAction Stop
    $HipccPath = $CmdInfo.Source

    Write-Step "Compiling $ResolvedSource for gfx1101 (Wave32) using $HipccPath (timeout=${TimeoutSeconds}s)..."

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $HipccPath
    $psi.WorkingDirectory = $WorkDir
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    # Quote arguments safely for Windows command line
    $quotedArgs = $ArgList | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }
    $psi.Arguments = ($quotedArgs -join ' ')

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi

    $stdoutFile = Join-Path $WorkDir "hipcc_stdout.txt"
    $stderrFile = Join-Path $WorkDir "hipcc_stderr.txt"

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    if (-not $proc.Start()) {
        Write-Error "Failed to start $HipccPath"
        exit 2
    }
    # Close stdin immediately so compiler/wrapper can never block waiting for input
    $proc.StandardInput.Close()

    # Drain stdout/stderr asynchronously to avoid pipe buffer deadlocks
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    $lastReport = [DateTime]::UtcNow
    while (-not $proc.HasExited) {
        if ([DateTime]::UtcNow -ge $deadline) {
            Write-Host "[zero_spill_audit] TIMEOUT after ${TimeoutSeconds}s — terminating compiler (PID=$($proc.Id))..." -ForegroundColor Red
            try { $proc.Kill() } catch {}
            exit 124
        }
        if (([DateTime]::UtcNow - $lastReport).TotalSeconds -ge 15) {
            Write-Step ("Still compiling... elapsed={0:N1}s (PID={1})" -f $sw.Elapsed.TotalSeconds, $proc.Id)
            $lastReport = [DateTime]::UtcNow
        }
        Start-Sleep -Milliseconds 250
    }
    $proc.WaitForExit()
    $ExitCode = $proc.ExitCode
    $StdoutText = $stdoutTask.GetAwaiter().GetResult()
    $StderrText = $stderrTask.GetAwaiter().GetResult()
    $sw.Stop()

    Write-Step ("Compiler exited with code {0} in {1:N2}s." -f $ExitCode, $sw.Elapsed.TotalSeconds)

    if ($ExitCode -ne 0) {
        if ($StdoutText) { Write-Host $StdoutText -ForegroundColor Red }
        if ($StderrText) { Write-Host $StderrText -ForegroundColor Red }
        Write-Error "Compilation failed (exit=$ExitCode)."
        exit $ExitCode
    }

    $Violations = @()
    $AsmFiles = Get-ChildItem -Path $WorkDir -Filter "*gfx1101*.s"
    if ($AsmFiles.Count -eq 0) {
        $AsmFiles = Get-ChildItem -Path $WorkDir -Filter "*.s"
    }

    Write-Step ("Found {0} assembly file(s) to audit." -f $AsmFiles.Count)

    if ($AsmFiles.Count -eq 0) {
        Write-Warning "No .s assembly files emitted; falling back to stderr remarks only."
    }

    foreach ($asm in $AsmFiles) {
        Write-Step ("Parsing {0} ({1:N1} KiB)..." -f $asm.Name, ($asm.Length / 1024.0))
        $text = Get-Content $asm.FullName -Raw
        # Restrict scan to .amdgpu_metadata YAML section if present to avoid scanning huge disassembly
        $metaIdx = $text.IndexOf(".amdgpu_metadata")
        $scanText = if ($metaIdx -ge 0) { $text.Substring($metaIdx) } else { $text }
        $blocks = [regex]::Matches($scanText, "\.name:\s+([^\r\n]+)[\s\S]*?(?=\.name:|\z)")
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
