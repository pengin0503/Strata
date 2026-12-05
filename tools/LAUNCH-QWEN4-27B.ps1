param(
    [Parameter(Mandatory = $false)]
    [string]$ModelPath = "K:\Qwen4-27B\qwen4-27b-trunk.gguf",

    [ValidateSet(32768, 65536, 131072, 262144)]
    [int]$MaxContext = 131072,

    [ValidateSet("auto", "int8", "k8v4", "q4_0", "octave_k3v3_compact")]
    [string]$KvFormat = "auto",

    [ValidateSet("none", "mtp", "dflash2")]
    [string]$SpecMode = "none",

    [string]$DFlash2Path = "",
    [ValidateSet(4096, 8192, 16384)]
    [int]$Prefill = 8192,

    [switch]$EnableWave25Exact,
    [switch]$EnableWddmSupervisor,
    [switch]$WithPlamoSidecar,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = "0"
$env:STRATA_V8_MULTIMODEL = "1"
$env:STRATA_Q4_27B_DAY0 = "1"

if ($SpecMode -eq "dflash2" -and [string]::IsNullOrWhiteSpace($DFlash2Path)) {
    throw "-DFlash2Path is required when -SpecMode dflash2 is selected."
}

$verifyArgs = @(
    (Join-Path $RepoRoot "tools\qwen4_27b_day0_setup.py"),
    "--ctx", "$MaxContext",
    "--kv", "$KvFormat",
    "--spec-mode", "$SpecMode",
    "--verify-only"
)
if (Test-Path $ModelPath) {
    $verifyArgs += @("--gguf", $ModelPath)
}
if ($WithPlamoSidecar) {
    $verifyArgs += "--with-plamo-sidecar"
}

Write-Host "[Qwen4-27B Day-0] Running Zero-Spill preflight verification..."
$planJson = & python @verifyArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "Qwen4-27B Day-0 preflight failed (FP8 detected or Zero-Spill cap exceeded)."
    exit 1
}
$planObj = $planJson | ConvertFrom-Json
$resolvedKv = $planObj.plan.kv_format

$templatePath = Join-Path $RepoRoot "strata-qwen4-27b-day0.template.json"
$cfg = Get-Content $templatePath -Raw | ConvertFrom-Json
$cfg.env.PSObject.Properties.Remove("GPU_MAX_HW_QUEUES")

if ($EnableWave25Exact) {
    $cfg.env.STRATA_GFX1101_DECODE_BUNDLE = "1"
    $cfg.env.STRATA_MMVF_WAVE = "1"
    $cfg.env.STRATA_Q8_WAVE = "1"
}
if ($EnableWddmSupervisor) {
    $cfg.env.STRATA_WDDM_VRAM_SUPERVISOR = "1"
}
if ($WithPlamoSidecar) {
    $cfg.env.STRATA_QWEN4_JA_PROXY = "1"
}

$argsList = [System.Collections.ArrayList]@($cfg.args)
for ($i = 0; $i -lt $argsList.Count - 1; $i++) {
    if ($argsList[$i] -eq "--max-context") { $argsList[$i + 1] = "$MaxContext" }
    elseif ($argsList[$i] -eq "--kv") { $argsList[$i + 1] = "$resolvedKv" }
    elseif ($argsList[$i] -eq "--prefill") { $argsList[$i + 1] = "$Prefill" }
    elseif ($argsList[$i] -eq "--native" -or $argsList[$i] -eq "--native-dense-gguf") { $argsList[$i + 1] = $ModelPath }
}
if ($SpecMode -eq "dflash2") {
    [void]$argsList.Add("--draft")
    [void]$argsList.Add("dflash2")
    [void]$argsList.Add("--draft-model")
    [void]$argsList.Add($DFlash2Path)
    [void]$argsList.Add("--draft-tap")
    [void]$argsList.Add("block-input")
}
$cfg.args = @($argsList)

$outPath = Join-Path $RepoRoot "strata-qwen4-27b.json"
if ($DryRun) {
    Write-Host "[Qwen4-27B Day-0] DryRun OK -> Mode=$($planObj.plan.mode), KV=$resolvedKv, VRAM=$($planObj.plan.vram_used_gib) GiB, RAM=$($planObj.plan.ram_used_gib) GiB"
    $cfg | ConvertTo-Json -Depth 6
    exit 0
}

$cfg | ConvertTo-Json -Depth 6 | Set-Content -Path $outPath -Encoding UTF8
Write-Host "[Qwen4-27B Day-0] Wrote $outPath (Mode=$($planObj.plan.mode), KV=$resolvedKv, VRAM=$($planObj.plan.vram_used_gib) GiB)"
