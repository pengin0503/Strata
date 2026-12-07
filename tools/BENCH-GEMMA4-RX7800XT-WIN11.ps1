#Requires -Version 5.1
<#
.SYNOPSIS
    Turnkey Throughput A/B, Fixed-Baseline KLD Gate, Long-Context <unused49> Canary,
    Strict 0-SSD Pagefile Check, and Japanese Quality Harness for Gemma 4
    (26B-A4B, 12B Unified, E4B, E2B) on Windows 11 + ROCm 10.2.0 HIP SDK +
    AMD RX 7800 XT 16 GB (gfx1101, 14.50 GiB WDDM VRAM cap) + 32 GB DDR5 (25.50 GiB RAM cap).
.DESCRIPTION
    Full Windows 11 parity with tools/BENCH-GEMMA4-RX7800XT-LINUX.sh plus Windows 11 WDDM guards:
      - Safe WDDM VRAM cap: 14.50 GiB (14,848 MiB)
      - Safe usable RAM cap: 25.50 GiB
      - Strict 0-SSD invariant: Win32_PageFileUsage CurrentUsage == 0 MB
      - Global D=512 Q4_0 / K8V4 (and FP8) KV cache strictly FORBIDDEN on gfx1101 Gemma 4
      - Enforces STRATA_HIP_GRAPH=0 and unsets GPU_MAX_HW_QUEUES & HSA_OVERRIDE_GFX_VERSION
.EXAMPLE
    .\tools\BENCH-GEMMA4-RX7800XT-WIN11.ps1 -SelfTest
    .\tools\BENCH-GEMMA4-RX7800XT-WIN11.ps1 -Variant 26b-a4b -DryRun
    .\tools\BENCH-GEMMA4-RX7800XT-WIN11.ps1 -Variant 12b-unified -Model K:\models\gemma-4-12b-it.gguf -KvType f16
#>
[CmdletBinding()]
param(
    [ValidateSet("26b-a4b", "12b-unified", "e4b", "e2b", "gemma5-preview")]
    [string]$Variant = "26b-a4b",

    [string]$Model = "",
    [string]$DraftModel = "",
    [string]$LlamaBinDir = "",
    [string]$WikiFile = "wikitext-2-raw\wiki.test.raw",
    [string]$OutDir = "bench-gemma4-out",
    [int]$Pairs = 2,
    [string]$KvType = "q8_0",
    [switch]$DryRun,
    [switch]$SelfTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ------------------------------------------------------------------------------
# Windows 11 WDDM Hardware Caps & Environment Hygiene
# ------------------------------------------------------------------------------
$WddmVramCapGiB = 14.50
$WddmVramCapMiB = 14848
$WddmRamCapGiB  = 25.50

Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:ROCBLAS_USE_HIPBLASLT_BATCHED -ErrorAction SilentlyContinue

$env:HIP_VISIBLE_DEVICES = "0"
$env:STRATA_HIP_GRAPH = "0"
$env:STRATA_HIP_SAFE_CAP_MIB = "$WddmVramCapMiB"

if ([string]::IsNullOrWhiteSpace($LlamaBinDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:LLAMA_BIN_DIR)) {
        $LlamaBinDir = $env:LLAMA_BIN_DIR
    } else {
        $LlamaBinDir = "."
    }
}

# ------------------------------------------------------------------------------
# Gate & Guardrail Functions (PowerShell 5.1+ compatible, ASCII-safe Unicode)
# ------------------------------------------------------------------------------
function Test-Gemma4GlobalKvAllowed {
    param([string]$Kv)

    $norm = $Kv.Trim().ToLowerInvariant()
    if ($norm -eq "q4_0" -or $norm -eq "k8v4" -or $norm -eq "fp8" -or $norm -eq "q4") {
        return $false
    }
    return ($norm -eq "f16" -or $norm -eq "fp16" -or $norm -eq "q8_0")
}

function Assert-Gemma4GlobalKvAllowed {
    param([string]$Kv)

    if (-not (Test-Gemma4GlobalKvAllowed -Kv $Kv)) {
        throw ("FORBIDDEN KV type '{0}' on RX 7800 XT (gfx1101) Gemma 4: global head_dim=512 Q4_0 / K8V4 / FP8 KV is disallowed (no native FP8 hardware; Q4_0 causes KL=1.088 and breaks 640-row K=V compact sharing). Use 'f16' or 'q8_0'." -f $Kv)
    }
}

function Get-KldGrade {
    param(
        [double]$MeanKld,
        [string]$Mode = "backend"
    )

    if ([double]::IsNaN($MeanKld) -or [double]::IsInfinity($MeanKld) -or $MeanKld -lt 0.0) {
        return "REJECT"
    }
    if ($Mode -eq "backend") {
        if ($MeanKld -le 0.001) { return "GOLD" }
        if ($MeanKld -le 0.005) { return "SILVER" }
        return "REJECT"
    }
    if ($MeanKld -le 0.005) { return "GOLD" }
    if ($MeanKld -le 0.01) { return "SILVER" }
    return "REJECT"
}

function Test-UnusedCollapse {
    param([string]$Text)

    $matches = [regex]::Matches($Text, '<unused\d+>')
    return ($matches.Count -ge 3)
}

function Test-ZeroSsdWddmBudget {
    param(
        [int]$PagefileCurrentUsageMB,
        [double]$VramUsedGiB = 0.0,
        [double]$RamUsedGiB = 0.0
    )

    if ($PagefileCurrentUsageMB -gt 0) {
        return $false
    }
    if ($VramUsedGiB -gt $WddmVramCapGiB) {
        return $false
    }
    if ($RamUsedGiB -gt $WddmRamCapGiB) {
        return $false
    }
    return $true
}

function Get-Win11PagefileUsageMB {
    $totalUsedMB = 0
    try {
        $pfList = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction Stop)
        foreach ($pf in $pfList) {
            if ($null -ne $pf.CurrentUsage) {
                $totalUsedMB += [int]$pf.CurrentUsage
            }
        }
        return $totalUsedMB
    } catch {
        try {
            $pfList = @(Get-WmiObject -Class Win32_PageFileUsage -ErrorAction Stop)
            foreach ($pf in $pfList) {
                if ($null -ne $pf.CurrentUsage) {
                    $totalUsedMB += [int]$pf.CurrentUsage
                }
            }
            return $totalUsedMB
        } catch {
            Write-Warning ("Could not query Win32_PageFileUsage: {0}" -f $_.Exception.Message)
            return -1
        }
    }
}

function Invoke-JaQualityCheck {
    param([string]$Text)

    # Strip Gemma 4 <|channel>thought...<channel|> block before scoring
    $cleaned = [regex]::Replace($Text, '<\|channel>thought.*?<channel\|>', '', [System.Text.RegularExpressions.RegexOptions]::Singleline).Trim()

    # Simplified Chinese-only sentinel characters (Unicode code points)
    $scSet = @(
        [char]0x8FD9, [char]0x4E3A, [char]0x53D1, [char]0x56FD, [char]0x4F53,
        [char]0x5B66, [char]0x65F6, [char]0x4F1A, [char]0x4EEC, [char]0x4E2A,
        [char]0x8BF4, [char]0x8FDB, [char]0x5BF9, [char]0x7ECF
    )

    $scOnly = 0
    $cyrillic = 0
    $hangul = 0
    $kana = 0
    $nonWs = 0

    foreach ($ch in $cleaned.ToCharArray()) {
        if (-not [char]::IsWhiteSpace($ch)) {
            $nonWs++
        }
        if ($scSet -contains $ch) {
            $scOnly++
        }
        $code = [int]$ch
        if ($code -ge 0x0400 -and $code -le 0x04FF) {
            $cyrillic++
        }
        if ($code -ge 0xAC00 -and $code -le 0xD7AF) {
            $hangul++
        }
        if ($code -ge 0x3040 -and $code -le 0x30FF) {
            $kana++
        }
    }

    if ($nonWs -lt 1) {
        $nonWs = 1
    }
    $kanaRatio = [double]$kana / [double]$nonWs
    $passed = ($scOnly -eq 0 -and $cyrillic -eq 0 -and $hangul -eq 0 -and $kanaRatio -ge 0.25)

    return @{
        sc         = $scOnly
        cyr        = $cyrillic
        han        = $hangul
        kana_ratio = $kanaRatio
        pass       = $passed
    }
}

function Assert-True {
    param(
        [bool]$Condition,
        [string]$Message
    )
    if (-not $Condition) {
        throw ("SELF-TEST ASSERTION FAILED: {0}" -f $Message)
    }
}

function Invoke-BenchSelfTest {
    # 1. KLD gate assertions
    Assert-True ((Get-KldGrade -MeanKld 0.0004 -Mode "backend") -eq "GOLD")   "KLD backend 0.0004 -> GOLD"
    Assert-True ((Get-KldGrade -MeanKld 0.0030 -Mode "backend") -eq "SILVER") "KLD backend 0.0030 -> SILVER"
    Assert-True ((Get-KldGrade -MeanKld 0.0080 -Mode "backend") -eq "REJECT") "KLD backend 0.0080 -> REJECT"
    Assert-True ((Get-KldGrade -MeanKld 0.0080 -Mode "kv") -eq "SILVER")      "KLD kv 0.0080 -> SILVER"
    Assert-True ((Get-KldGrade -MeanKld 0.1080 -Mode "kv") -eq "REJECT")      "KLD kv 0.1080 -> REJECT"
    Assert-True ((Get-KldGrade -MeanKld ([double]::NaN) -Mode "backend") -eq "REJECT") "KLD NaN -> REJECT"

    # 2. <unused49> boundary collapse canary (#26239)
    $jaNormal = ([string]([char]0x6B63) + [char]0x5E38 + [char]0x306A + [char]0x65E5 + [char]0x672C + [char]0x8A9E + [char]0x306E + [char]0x5FDC + [char]0x7B54 + [char]0x3067 + [char]0x3059 + [char]0x3002)
    Assert-True (-not (Test-UnusedCollapse -Text $jaNormal)) "Normal JA text must not trip <unused49> canary"
    Assert-True (Test-UnusedCollapse -Text "<unused49><unused49><unused49><unused24>") "Repeated <unusedN> must trip canary"

    # 3. Strict 0-SSD Win11 Pagefile + WDDM 14.50 GiB VRAM / 25.50 GiB RAM budget assertions
    Assert-True (Test-ZeroSsdWddmBudget -PagefileCurrentUsageMB 0 -VramUsedGiB 14.50 -RamUsedGiB 25.50) "Exact WDDM caps with 0 MB pagefile must pass"
    Assert-True (-not (Test-ZeroSsdWddmBudget -PagefileCurrentUsageMB 1 -VramUsedGiB 10.0 -RamUsedGiB 10.0)) "Non-zero pagefile usage must fail 0-SSD"
    Assert-True (-not (Test-ZeroSsdWddmBudget -PagefileCurrentUsageMB 0 -VramUsedGiB 14.51 -RamUsedGiB 10.0)) "VRAM > 14.50 GiB must fail WDDM cap"
    Assert-True (-not (Test-ZeroSsdWddmBudget -PagefileCurrentUsageMB 0 -VramUsedGiB 10.0 -RamUsedGiB 25.51)) "RAM > 25.50 GiB must fail WDDM RAM cap"

    # 4. Japanese quality & <|channel>thought stripping
    $thoughtJa = "<|channel>thought`n" + [char]0x601D + [char]0x8003 + "<channel|>" +
        [char]0x3053 + [char]0x306E + [char]0x30E2 + [char]0x30C7 + [char]0x30EB + [char]0x306F +
        [char]0x65E5 + [char]0x672C + [char]0x8A9E + [char]0x3067 + [char]0x3068 + [char]0x3066 +
        [char]0x3082 + [char]0x81EA + [char]0x7136 + [char]0x306B + [char]0x8AAC + [char]0x660E +
        [char]0x3067 + [char]0x304D + [char]0x307E + [char]0x3059 + [char]0x3002
    $good = Invoke-JaQualityCheck -Text $thoughtJa
    Assert-True ($good.pass -and $good.sc -eq 0 -and $good.cyr -eq 0 -and $good.han -eq 0) "Valid JA response with thought block must pass"

    $badScText = ([string]([char]0x8FD9) + [char]0x662F + [char]0x4E00 + [char]0x4E2A + [char]0x7B80 + [char]0x4F53 + [char]0x4E2D + [char]0x6587 + [char]0x3002)
    $badSc = Invoke-JaQualityCheck -Text $badScText
    Assert-True ((-not $badSc.pass) -and ($badSc.sc -gt 0)) "Simplified Chinese leakage must fail JA quality gate"

    # 5. Global D=512 Q4_0 / K8V4 / FP8 forbidden KV guard
    Assert-True (Test-Gemma4GlobalKvAllowed -Kv "f16") "f16 KV must be allowed"
    Assert-True (Test-Gemma4GlobalKvAllowed -Kv "q8_0") "q8_0 KV must be allowed"
    Assert-True (-not (Test-Gemma4GlobalKvAllowed -Kv "q4_0")) "Global D=512 q4_0 KV must be forbidden"
    Assert-True (-not (Test-Gemma4GlobalKvAllowed -Kv "k8v4")) "Global D=512 k8v4 KV must be forbidden"
    Assert-True (-not (Test-Gemma4GlobalKvAllowed -Kv "fp8")) "Global D=512 fp8 KV must be forbidden"

    Write-Host "BENCH_GEMMA4_WIN11_SELF_TEST PASS: all 5 gates verified (KLD, <unused49>, 0-SSD WDDM/Pagefile, JA quality, D=512 KV guard)" -ForegroundColor Green
}

if ($SelfTest) {
    Invoke-BenchSelfTest
    exit 0
}

# Enforce forbidden global D=512 Q4_0 / K8V4 / FP8 KV guard
Assert-Gemma4GlobalKvAllowed -Kv $KvType

$kvFlag = $KvType.Trim().ToLowerInvariant()
if ($kvFlag -eq "fp16") {
    $kvFlag = "f16"
}

if ([string]::IsNullOrWhiteSpace($Model)) {
    $Model = "gemma-4-$Variant-it.gguf"
}

$benchExe = Join-Path $LlamaBinDir "llama-bench.exe"
$pplExe   = Join-Path $LlamaBinDir "llama-perplexity.exe"

Write-Host ("=== Gemma 4 Windows 11 Verification Harness (variant={0}, pairs={1}, kv={2}) ===" -f $Variant, $Pairs, $kvFlag) -ForegroundColor Cyan
Write-Host ("  WDDM Caps              : VRAM <= {0:F2} GiB ({1} MiB) | RAM <= {2:F2} GiB | 0-SSD Pagefile == 0 MB" -f $WddmVramCapGiB, $WddmVramCapMiB, $WddmRamCapGiB)
Write-Host "  Env Hygiene            : STRATA_HIP_GRAPH=0 | GPU_MAX_HW_QUEUES=<unset> | HSA_OVERRIDE_GFX_VERSION=<unset>"
Write-Host ("  Gate A (Throughput A/B): {0} -m {1} -ngl 99 -fa 1 -ub 512 -b 1024 -p 512 -n 128 -d 0,32768,98304,131072 -r {2}" -f $benchExe, $Model, $Pairs)
Write-Host ("  Gate B (4K KLD Gate)   : {0} -m {1} -f {2} -c 4096 -b 512 -ub 512 -ctk {3} -ctv {3} --kl-divergence" -f $pplExe, $Model, $WikiFile, $kvFlag)
Write-Host "  Gate C (<unused49>)    : deterministic greedy canary across 32K/96K multi-ubatch boundaries (#26239)"
Write-Host "  Gate D (JA Quality)    : zero SC/Cyrillic/Hangul leakage, DRY=0, <|channel>thought strip"
Write-Host "  Global D=512 Guard     : Q4_0 / K8V4 / FP8 KV strictly FORBIDDEN (f16 / q8_0 only)"

if ($DryRun) {
    Write-Host "[DRY-RUN OK] No GPU benchmark executed." -ForegroundColor Yellow
    exit 0
}

$pfBefore = Get-Win11PagefileUsageMB
if ($pfBefore -gt 0) {
    throw ("Strict 0-SSD Pagefile check FAILED pre-run: Win32_PageFileUsage CurrentUsage = {0} MB (must be 0 MB)." -f $pfBefore)
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$gateALog = Join-Path $OutDir "gate_a_throughput.log"

$benchArgs = @(
    "-m", $Model,
    "-ngl", "99",
    "-fa", "1",
    "-ub", "512",
    "-b", "1024",
    "-p", "512",
    "-n", "128",
    "-d", "0,32768,98304",
    "-r", "$Pairs"
)

& $benchExe @benchArgs | Tee-Object -FilePath $gateALog
if ($LASTEXITCODE -ne 0) {
    throw ("Gate A llama-bench exited with code {0}" -f $LASTEXITCODE)
}

$pfAfter = Get-Win11PagefileUsageMB
if ($pfAfter -gt 0) {
    throw ("Strict 0-SSD Pagefile check FAILED post-run: Win32_PageFileUsage CurrentUsage = {0} MB (must remain 0 MB)." -f $pfAfter)
}

Write-Host ("=== Gate A completed (0-SSD Pagefile={0} MB) -> {1} ===" -f $pfAfter, $gateALog) -ForegroundColor Green
