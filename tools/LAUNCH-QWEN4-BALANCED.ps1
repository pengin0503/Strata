param(
    [ValidateSet(32768, 65536, 131072, 262144)]
    [int]$MaxContext = 131072,

    [ValidateSet(4096, 8192, 16384)]
    [int]$Prefill = 8192,

    [ValidateSet("int8", "k8v4", "q4_0")]
    [string]$KvFormat = "int8",

    [switch]$EnableDFlash2,
    [string]$DFlash2Pack = "K:\Qwen4-35B-A3B\dflash2-qwen4-q4.pack",
    [string]$DraftVocab = "K:\Qwen4-35B-A3B\draft_vocab_qwen4_full.bin",
    [int]$Spec = 3,

    [switch]$LoopMode,
    [ValidateSet(2, 3)]
    [int]$LoopPasses = 2,
    [string]$LoopAdapter = "K:\Qwen4-35B-A3B\alesha-v3-adapter.gguf",
    [switch]$AllowLoopWithMtp,

    [switch]$EnableWave25Exact,
    [switch]$EnablePleHotCache,
    [ValidateRange(0, 512)]
    [int]$PleHotCacheMb = 256,
    [switch]$EnableWddmSupervisor,
    [switch]$WithPlamoSidecar,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

# Wave 16-24 RX 7800 XT invariant: NEVER set GPU_MAX_HW_QUEUES=1 (-38% 16K prefill) or 6 (TheRock #9306 hang)
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = "0"

if ($EnableDFlash2 -and $LoopMode) {
    throw "-EnableDFlash2 and -LoopMode are mutually exclusive."
}

$templatePath = Join-Path $RepoRoot "strata-qwen4-balanced.template.json"
$cfg = Get-Content $templatePath -Raw | ConvertFrom-Json
$cfg.env.PSObject.Properties.Remove("GPU_MAX_HW_QUEUES")

if ($EnableWave25Exact) {
    $cfg.env.STRATA_GFX1101_DECODE_BUNDLE = "1"
    $cfg.env.STRATA_MMVF_WAVE = "1"
    $cfg.env.STRATA_Q8_WAVE = "1"
    $cfg.env.STRATA_ATTN_RDNA3_DPP = "1"
    $cfg.env.STRATA_KV_Q8_RDNA3_WIDE = "1"
    $cfg.env.STRATA_DP4A_R2 = "1"
}
if ($EnablePleHotCache) {
    $cfg.env.STRATA_PLE_HOT_CACHE_MB = "$PleHotCacheMb"
    $cfg.env.STRATA_PLE_HOT_SCAN_GUARD = "1"
}
if ($EnableWddmSupervisor) {
    $cfg.env.STRATA_WDDM_VRAM_SUPERVISOR = "1"
}
if ($WithPlamoSidecar) {
    $cfg.env.STRATA_QWEN4_JA_PROXY = "1"
}
if ($LoopMode) {
    $cfg.env.STRATA_ALESHA_V3_LOOP = "1"
    $cfg.env.STRATA_ALESHA_V3_PASSES = "$LoopPasses"
    $cfg.env.STRATA_ALESHA_V3_ADAPTER = $LoopAdapter
    if ($AllowLoopWithMtp) {
        $cfg.env.STRATA_ALESHA_V3_ALLOW_MTP = "1"
    }
}

$argsList = [System.Collections.ArrayList]@($cfg.args)
for ($i = 0; $i -lt $argsList.Count - 1; $i++) {
    if ($argsList[$i] -eq "--max-context") { $argsList[$i + 1] = "$MaxContext" }
    elseif ($argsList[$i] -eq "--prefill") { $argsList[$i + 1] = "$Prefill" }
    elseif ($argsList[$i] -eq "--kv") { $argsList[$i + 1] = $KvFormat }
    elseif ($argsList[$i] -eq "--spec") { $argsList[$i + 1] = "$(if ($EnableDFlash2 -and $Spec -eq 3) { 6 } else { $Spec })" }
}

if ($EnableDFlash2) {
    [void]$argsList.Add("--draft")
    [void]$argsList.Add("dflash2")
    [void]$argsList.Add("--draft-model")
    [void]$argsList.Add($DFlash2Pack)
    [void]$argsList.Add("--mtp-draft-vocab")
    [void]$argsList.Add($DraftVocab)
    [void]$argsList.Add("--draft-tap")
    [void]$argsList.Add("block-input")
}
$cfg.args = @($argsList)

$outPath = Join-Path $RepoRoot "strata-qwen4-balanced.json"
if ($DryRun) {
    Write-Host "[Qwen4 Balanced Wave 25] DryRun OK -> Ctx=$MaxContext Prefill=$Prefill KV=$KvFormat DFlash2=$EnableDFlash2 Wave25Exact=$EnableWave25Exact"
    $cfg | ConvertTo-Json -Depth 6
    exit 0
}

$cfg | ConvertTo-Json -Depth 6 | Set-Content -Path $outPath -Encoding UTF8
Write-Host "[Qwen4 Balanced Wave 25] Wrote $outPath"

$desktopCandidates = @(
    (Join-Path $RepoRoot "app\desktop\strata-desktop.exe"),
    (Join-Path $RepoRoot "Strata.exe")
)
$desktopExe = $desktopCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($desktopExe) {
    Start-Process -FilePath $desktopExe
} else {
    Write-Host "[Qwen4 Balanced Wave 25] Desktop executable not found in repo root; config written to $outPath."
}
