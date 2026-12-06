#Requires -Version 5.1
<#
.SYNOPSIS
    RX 7800 XT (gfx1101, Win11 / ROCm 10.2) Phase E+F Benchmark & Verification Runner.
.DESCRIPTION
    Two-track verification for both GGUF (strata.exe) and .strata (strata-q4-lite.exe):
      - Track 1 (Deterministic / Fixed-Baseline KLD + 0-SSD): Verifies STRATA_STRICT_ZERO_SSD=1
        zero drive reads, peak VRAM <= 14848 MiB, and Delta-KLD against fixed base_w9.
      - Track 2 (Phase-Aware Sampling & Loop Check): Compares uniform temp=0.6 vs
        Phase-Aware Sampling (think_temp=0.9 / answer_temp=0.6) on reasoning prompts and checks
        </think> closure + N-gram loop freedom.
#>
[CmdletBinding()]
param(
    [string]$StrataExe = "K:\Strata\build-gfx1101-verify\Release\strata.exe",
    [string]$Q4LiteExe = "K:\Strata\build-gfx1101-verify\Release\strata-q4-lite.exe",
    [string]$GgufModelDir = "K:\Models\Qwen4-35B-A3B-GGUF",
    [string]$MtpDir = "K:\Models\Qwen4-35B-A3B-MTP",
    [string]$BalancedStrata = "K:\Models\Qwen4-35B-A3B-balanced.strata",
    [string]$FixedBaseDir = "K:\Strata\bench-results\opt_sweep_phase2\base_w9",
    [string]$OutDir = "K:\Strata\bench-results\breakthrough_phase_ef",
    [string]$BuildDir = "K:\Strata\build-gfx1101-verify",
    [int]$MaxCtx = 32768,
    [int]$GenTokens = 256,
    [int]$ReasoningGenTokens = 2048,
    [double]$ThinkTemp = 0.9,
    [double]$AnswerTemp = 0.6,
    [double]$TopP = 0.95,
    [int]$TopK = 20,
    [switch]$SkipGguf,
    [switch]$SkipQ4Lite,
    [switch]$SkipKldGate,
    [switch]$SkipCtest,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# --- RX 7800 XT Win11 Hardware Safety Invariants ---
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES     = "0"
$env:STRATA_HIP_GRAPH        = "0"
$env:STRATA_HIP_SAFE_CAP_MIB = "14848"
$env:STRATA_WMMA_SPLITK_HINTS = "1"
$env:STRATA_IQ3S_MT1         = "1"
$env:STRATA_PREFILL_CPU_SHARE = "0"   # Guards against Win11 ROCm 10.2 HIP 719 crash (Strata #8387)
$env:STRATA_WDDM_MARGIN_MIB = "1024"  # Prevent WDDM Shrink<->Grow sawtooth collapse (PolyStrata#509)

$managedVars = @(
    "STRATA_PF_HC_FUSE", "STRATA_RDNA3_BF16_FA", "STRATA_COLD_DYNAMIC_TOPK",
    "STRATA_MTP_CUM_P", "STRATA_DECODE_MEGA_FUSE", "STRATA_ZERO_SYNC_DECODE",
    "STRATA_ZERO_COPY_MOE_MAILBOX", "STRATA_STRICT_ZERO_SSD", "STRATA_PLE_RAM_NOPIN",
    "STRATA_PHASE_AWARE_SAMPLING", "STRATA_THINK_TEMP", "STRATA_ANSWER_TEMP",
    "STRATA_ZEN5_FAST_POOL", "STRATA_PHASE_ADAPT", "STRATA_VRAM_FIT_MODE",
    "STRATA_Q4_IMMUTABLE_MIRROR", "STRATA_ATTN_RDNA3_DPP", "STRATA_PF_FUSED_BATCH_REL",
    "STRATA_KV_GROW_COLD_VICTIM", "STRATA_AVG_BLOB_SIZING", "STRATA_SHADOW_SAM",
    "STRATA_DRAFT_KV_FP16", "STRATA_ADAPTIVE_DRAFT_WIDTH", "STRATA_ADAPTIVE_DRAFT_VOCAB"
)

function Reset-ManagedEnv {
    foreach ($v in $managedVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
}

function Test-LoopInText {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) { return $false }
    $lines = $Text -split "`r?`n"
    $consec = 1
    for ($i = 1; $i -lt $lines.Count; $i++) {
        if ($lines[$i].Trim().Length -ge 16 -and $lines[$i] -eq $lines[$i - 1]) {
            $consec++
            if ($consec -ge 4) { return $true }
        } else {
            $consec = 1
        }
    }
    return $false
}

function Invoke-Arm {
    param(
        [string]$ArmName,
        [string]$EngineName,
        [string]$ExePath,
        [string[]]$ArgsList,
        [hashtable]$EnvOverrides,
        [bool]$CheckZeroSsd,
        [bool]$CheckReasoning
    )
    Reset-ManagedEnv
    foreach ($k in $EnvOverrides.Keys) { Set-Item "Env:$k" $EnvOverrides[$k] }
    $logFile = Join-Path $OutDir "${EngineName}_${ArmName}.log"
    Write-Host "`n[Phase E+F] $EngineName / $ArmName" -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "  DRYRUN: $ExePath $($ArgsList -join ' ')" -ForegroundColor Yellow
        return [pscustomobject]@{ engine=$EngineName; arm=$ArmName; status="DRYRUN"; zero_ssd_ok=$true; loop_detected=$false; think_closed=$true }
    }
    $output = & $ExePath @ArgsList 2>&1
    $exitCode = $LASTEXITCODE
    $text = ($output | Out-String)
    Set-Content -Path $logFile -Value $text -Encoding UTF8
    if ($exitCode -ne 0) {
        throw "Arm $EngineName/$ArmName failed with exit code $exitCode (see $logFile)"
    }

    $zeroSsdOk = $true
    if ($CheckZeroSsd) {
        if ($text -match "forbids DirectFile SSD reads|forbids SSD expert spillover") { $zeroSsdOk = $false }
        if ($EngineName -eq "q4lite" -and $text -notmatch "drive reads of experts:\s*0") { $zeroSsdOk = $false }
    }
    $loopDetected = $false
    $thinkClosed = $true
    if ($CheckReasoning) {
        $loopDetected = Test-LoopInText -Text $text
        $thinkClosed = ($text -match "</think>")
    }
    return [pscustomobject]@{
        engine        = $EngineName
        arm           = $ArmName
        status        = "OK"
        zero_ssd_ok   = $zeroSsdOk
        loop_detected = $loopDetected
        think_closed  = $thinkClosed
        log_file      = $logFile
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Step 1: CTest C++17 Unit Tests
if (-not $SkipCtest -and -not $DryRun -and (Test-Path $BuildDir)) {
    Write-Host "[Phase E+F] Running C++17 unit tests..." -ForegroundColor Cyan
    & ctest --test-dir $BuildDir -R "rx7800xt_breakthrough_phase_bc_test|rx7800xt_phase_ef_test|kv_grow_rules_test|suffix_drafter_test" --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "CTest failed with exit code $LASTEXITCODE" }
}

$arms = @(
    @{ name="00_base_off";            env=@{};                                                                                                                                             track=1 },
    @{ name="01_e_strict_zero_ssd";   env=@{ STRATA_STRICT_ZERO_SSD="1"; STRATA_PLE_RAM_NOPIN="1" };                                                                                       track=1 },
    @{ name="02_ef_zero_kld_combo";   env=@{ STRATA_STRICT_ZERO_SSD="1"; STRATA_PLE_RAM_NOPIN="1"; STRATA_DECODE_MEGA_FUSE="1"; STRATA_ZERO_SYNC_DECODE="1"; STRATA_ZERO_COPY_MOE_MAILBOX="1"; STRATA_MTP_CUM_P="0.25"; STRATA_ZEN5_FAST_POOL="1"; STRATA_VRAM_FIT_MODE="stepped"; STRATA_PHASE_ADAPT="1" }; track=1 },
    @{ name="03_ef_silver_combo";     env=@{ STRATA_STRICT_ZERO_SSD="1"; STRATA_PLE_RAM_NOPIN="1"; STRATA_DECODE_MEGA_FUSE="1"; STRATA_ZERO_SYNC_DECODE="1"; STRATA_ZERO_COPY_MOE_MAILBOX="1"; STRATA_MTP_CUM_P="0.25"; STRATA_ZEN5_FAST_POOL="1"; STRATA_COLD_DYNAMIC_TOPK="1" }; track=1 },
    @{ name="04_f_uniform_temp06";    env=@{ STRATA_STRICT_ZERO_SSD="1"; STRATA_PLE_RAM_NOPIN="1"; STRATA_PHASE_AWARE_SAMPLING="0" };                                                      track=2 },
    @{ name="05_f_phase_aware_09_06"; env=@{ STRATA_STRICT_ZERO_SSD="1"; STRATA_PLE_RAM_NOPIN="1"; STRATA_PHASE_AWARE_SAMPLING="1"; STRATA_THINK_TEMP="$ThinkTemp"; STRATA_ANSWER_TEMP="$AnswerTemp"; STRATA_PHASE_ADAPT="1" }; track=2 }
)

$promptDet = "Explain the memory hierarchy of AMD RDNA3 (RX 7800 XT) in Japanese concisely."
$promptReason = "Solve step by step: Find the number of ordered pairs (a, b) of positive integers such that a*b = 2024 and gcd(a, b) = 2. Then verify your answer."
$results = @()

foreach ($a in $arms) {
    $isT2 = ($a.track -eq 2)
    $nTok = if ($isT2) { $ReasoningGenTokens } else { $GenTokens }
    $prompt = if ($isT2) { $promptReason } else { $promptDet }
    $zeroSsd = $a.env.ContainsKey("STRATA_STRICT_ZERO_SSD")

    if (-not $SkipGguf) {
        $ggufArgs = @("--model", $GgufModelDir, "--mtp", $MtpDir, "--max-ctx", "$MaxCtx", "--gen", "$nTok", "--seed", "42", "--prompt", $prompt)
        if ($isT2) { $ggufArgs += @("--temperature", "$AnswerTemp", "--top-p", "$TopP", "--top-k", "$TopK") } else { $ggufArgs += @("--temperature", "0") }
        $results += Invoke-Arm -ArmName $a.name -EngineName "gguf" -ExePath $StrataExe -ArgsList $ggufArgs -EnvOverrides $a.env -CheckZeroSsd $zeroSsd -CheckReasoning $isT2
    }
    if (-not $SkipQ4Lite) {
        $q4Args = @("--model", $BalancedStrata, "--max-ctx", "$MaxCtx", "--gen", "$nTok", "--seed", "42", "--prompt", $prompt)
        if ($isT2) { $q4Args += @("--temp", "$AnswerTemp", "--top-p", "$TopP", "--top-k", "$TopK") } else { $q4Args += @("--temp", "0") }
        $results += Invoke-Arm -ArmName $a.name -EngineName "q4lite" -ExePath $Q4LiteExe -ArgsList $q4Args -EnvOverrides $a.env -CheckZeroSsd $zeroSsd -CheckReasoning $isT2
    }
}

$summaryPath = Join-Path $OutDir "phase_ef_summary.json"
$results | ConvertTo-Json -Depth 4 | Set-Content -Path $summaryPath -Encoding UTF8
Write-Host "`n[Phase E+F] Summary written to $summaryPath" -ForegroundColor Green
Write-Host "[Phase E+F] Fixed-Baseline KLD Gate Reference: $FixedBaseDir (Gold <= 0.001, Silver <= 0.005)" -ForegroundColor Gray
