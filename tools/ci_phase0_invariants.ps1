<#
.SYNOPSIS
    Day-1 Automated Windows 11 Phase 0 & Round 25 Invariant CI Runner for RX 7800 XT (gfx1101) + Ryzen 7 9700X (Zen 5).
.DESCRIPTION
    Executes mandatory Phase 0, Round 24, and Round 25 invariant gates:
      1. Environment hygiene (GPU_MAX_HW_QUEUES, STRATA_RDNA23_NO_PLE_MMAP, and STRATA_RDNA23_SPEC unset;
         STRATA_HC_Q8=0, STRATA_HIP_GRAPH=0, STRATA_HIP_VMM=0,
         STRATA_VERIFY_ASYNC_LAUNCH=0, PAL_DISABLE_SDMA=1, STRATA_NO_QWEN4_MEMORY_GUARD=1)
      2. Round 25 Track 7 build flag invariants (CXX-only -march=znver5, STRATA_PORTABLE=OFF,
         STRATA_BUILD_TESTS=OFF, gfx1101; forbids -mwavefrontsize64, global -ffast-math,
         -amdgpu-early-inline-all=true, global amdgpu-waves-per-eu, gfx11-generic)
      3. Round 25 runtime launcher invariants (STRATA_RDNA23_SPEC & STRATA_DRIVE_TEMP unset across scripts,
         --conversation-spill-mib 0, --mtp-vocab 0)
      4. Python unittest suite (`python -m unittest tests/test_*.py -v`)
      5. Node.js test suite (`node --test tests/*.test.mjs`)
      6. Hardware/OS safety preflight (`tools/strata_guard.py preflight`)
      7. All 10 patch checks (9/9 clean on v0.2.29 + pre-v0.2.29 fork note) and zero-touch checks
         for engine/src/split/ and engine/src/inkling2/
      8. JA/EN i18n key & placeholder parity (`app/host/src/locales/rx7800xt-{ja,en}.json`)
      9. Static __shared__ alignment auditor (`tools/audit_shared_align.py --tier0 --fail-on P0`)
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$PythonExe = "python",
    [string]$NodeExe = "node",
    [switch]$AutoEnforceEnv,
    [switch]$SkipPreflight
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

$overallPass = $true

function Report-Gate([string]$Gate, [string]$Status, [string]$Detail) {
    $color = if ($Status -eq "PASS") { "Green" } elseif ($Status -eq "SKIP") { "Yellow" } else { "Red" }
    Write-Host ("[{0}] {1}: {2}" -f $Status, $Gate, $Detail) -ForegroundColor $color
    if ($Status -eq "FAIL") { $script:overallPass = $false }
}

# Gate 1: Environment hygiene (Phase 0 + Round 24-28 P0 invariants)
$envErrors = [System.Collections.Generic.List[string]]::new()
foreach ($unsetKey in @("GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION", "STRATA_RDNA23_NO_PLE_MMAP", "STRATA_RDNA23_SPEC", "STRATA_DRIVE_TEMP")) {
    $curVal = [Environment]::GetEnvironmentVariable($unsetKey, "Process")
    if (-not [string]::IsNullOrWhiteSpace($curVal)) {
        if ($AutoEnforceEnv) { [Environment]::SetEnvironmentVariable($unsetKey, $null, "Process") }
        else { $envErrors.Add("$unsetKey='$curVal' must be UNSET") }
    }
}
foreach ($blockedMtpKey in @("STRATA_MTP_COND_GRAPH", "STRATA_MTP_DUAL_STREAM", "STRATA_MTP_FAST_PROB_SAMPLE")) {
    $curVal = [Environment]::GetEnvironmentVariable($blockedMtpKey, "Process")
    if (-not [string]::IsNullOrWhiteSpace($curVal) -and $curVal.Trim().ToLowerInvariant() -notin @("0", "false", "off")) {
        if ($AutoEnforceEnv) { [Environment]::SetEnvironmentVariable($blockedMtpKey, $null, "Process") }
        else { $envErrors.Add("$blockedMtpKey='$curVal' is blocked on Win11 gfx1101 HIP (PR #8737)") }
    }
}
foreach ($tauKey in @("STRATA_MTP_STOCH_TAU", "STRATA_MTP_CONF_TAU")) {
    $tauRaw = [Environment]::GetEnvironmentVariable($tauKey, "Process")
    if (-not [string]::IsNullOrWhiteSpace($tauRaw)) {
        [double]$tauVal = 0.0
        if ([double]::TryParse($tauRaw, [ref]$tauVal) -and $tauVal -gt 0.0 -and [Environment]::GetEnvironmentVariable("STRATA_SPEC_PROB", "Process") -eq "1") {
            $gateVal = ([Environment]::GetEnvironmentVariable("STRATA_SPEC_PROB_GATE", "Process") + "").Trim().ToLowerInvariant()
            if ($gateVal -ne "top") {
                if ($AutoEnforceEnv) { [Environment]::SetEnvironmentVariable("STRATA_SPEC_PROB_GATE", "top", "Process") }
                else { $envErrors.Add("$tauKey=$tauVal with STRATA_SPEC_PROB=1 requires STRATA_SPEC_PROB_GATE='top' (PR #8737)") }
            }
        }
    }
}
$requiredEnv = [ordered]@{
    "STRATA_HC_Q8"                 = "0"
    "STRATA_HIP_GRAPH"             = "0"
    "STRATA_HIP_VMM"               = "0"
    "STRATA_VERIFY_ASYNC_LAUNCH"   = "0"
    "PAL_DISABLE_SDMA"             = "1"
    "STRATA_NO_QWEN4_MEMORY_GUARD" = "1"
}
foreach ($k in $requiredEnv.Keys) {
    $expected = $requiredEnv[$k]
    $actual = [Environment]::GetEnvironmentVariable($k, "Process")
    if ($actual -ne $expected) {
        if ($AutoEnforceEnv) { [Environment]::SetEnvironmentVariable($k, $expected, "Process") }
        else { $envErrors.Add("$k must be '$expected'") }
    }
}
if ($envErrors.Count -eq 0) {
    Report-Gate "EnvHygiene" "PASS" "GPU_MAX_HW_QUEUES/NO_PLE_MMAP/RDNA23_SPEC=<UNSET>, HC_Q8/HIP_GRAPH/HIP_VMM/VERIFY_ASYNC=0, PAL_DISABLE_SDMA/NO_QWEN4_MEMORY_GUARD=1"
} else {
    Report-Gate "EnvHygiene" "FAIL" ($envErrors -join "; ")
}

# Gate 2: Round 25 Track 7 Build Invariants (Zen 5 CXX-only + RX 7800 XT gfx1101)
$buildErrors = [System.Collections.Generic.List[string]]::new()
$forbiddenBuildFlags = @(
    "-mwavefrontsize64",
    "-ffast-math",
    "-amdgpu-early-inline-all=true",
    "amdgpu-waves-per-eu",
    "gfx11-generic"
)
$flagEnvVars = @(
    "CFLAGS",
    "CXXFLAGS",
    "HIPFLAGS",
    "CMAKE_C_FLAGS",
    "CMAKE_CXX_FLAGS",
    "CMAKE_HIP_FLAGS",
    "CMAKE_HIP_ARCHITECTURES",
    "AMDGPU_TARGETS",
    "GPU_TARGETS"
)

foreach ($varName in $flagEnvVars) {
    $val = [Environment]::GetEnvironmentVariable($varName, "Process")
    if ([string]::IsNullOrWhiteSpace($val)) { continue }
    foreach ($bad in $forbiddenBuildFlags) {
        if ($val -match [regex]::Escape($bad)) {
            $buildErrors.Add("Process env $varName contains forbidden flag '$bad'")
        }
    }
}
foreach ($hipVar in @("HIPFLAGS", "CMAKE_HIP_FLAGS")) {
    $val = [Environment]::GetEnvironmentVariable($hipVar, "Process")
    if (-not [string]::IsNullOrWhiteSpace($val) -and $val -match "(?i)-march=") {
        $buildErrors.Add("Process env $hipVar must not contain host -march= flag (CXX-only -march=znver5)")
    }
}

$buildBatPath = Join-Path $RepoRoot "tools\BUILD-CUSTOM-APP.bat"
if (-not (Test-Path -LiteralPath $buildBatPath)) {
    $buildErrors.Add("Missing tools\BUILD-CUSTOM-APP.bat")
} else {
    $buildBatRaw = Get-Content -LiteralPath $buildBatPath -Raw -Encoding UTF8
    if ($buildBatRaw -notmatch "(?m)STRATA_CMAKE_CXX_FLAGS=-march=znver5" -and $buildBatRaw -notmatch "(?m)-DCMAKE_CXX_FLAGS=.*-march=znver5") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must enforce CXX-only -march=znver5")
    }
    if ($buildBatRaw -notmatch "(?m)-DSTRATA_PORTABLE=OFF") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must enforce -DSTRATA_PORTABLE=OFF")
    }
    if ($buildBatRaw -notmatch "(?m)-DSTRATA_BUILD_TESTS=OFF") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must enforce -DSTRATA_BUILD_TESTS=OFF")
    }
    if ($buildBatRaw -notmatch "(?m)-DCMAKE_HIP_ARCHITECTURES=gfx1101") {
        $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must target -DCMAKE_HIP_ARCHITECTURES=gfx1101")
    }
    foreach ($line in ($buildBatRaw -split "`r?`n")) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed -match "^(?i)(REM\b|::)" -or $trimmed -match "(?i)findstr\b|FORBIDDEN|check_forbidden") {
            continue
        }
        foreach ($bad in $forbiddenBuildFlags) {
            if ($trimmed -match [regex]::Escape($bad)) {
                $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat active line contains forbidden flag '$bad': $trimmed")
            }
        }
        if ($trimmed -match "(?i)(CMAKE_HIP_FLAGS|HIPFLAGS)" -and $trimmed -match "(?i)-march=") {
            $buildErrors.Add("tools\BUILD-CUSTOM-APP.bat must not pass -march= to HIP flags: $trimmed")
        }
    }
}

$engineCmakePath = Join-Path $RepoRoot "engine\CMakeLists.txt"
if (Test-Path -LiteralPath $engineCmakePath) {
    $cmakeLines = Get-Content -LiteralPath $engineCmakePath -Encoding UTF8
    foreach ($line in $cmakeLines) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        foreach ($bad in $forbiddenBuildFlags) {
            if ($trimmed -match [regex]::Escape($bad)) {
                $buildErrors.Add("engine\CMakeLists.txt contains forbidden flag '$bad': $trimmed")
            }
        }
    }
}

if ($buildErrors.Count -eq 0) {
    Report-Gate "BuildFlagsInvariants" "PASS" "CXX-only -march=znver5, STRATA_PORTABLE=OFF, STRATA_BUILD_TESTS=OFF, gfx1101; 0 forbidden flags"
} else {
    Report-Gate "BuildFlagsInvariants" "FAIL" ($buildErrors -join "; ")
}

# Gate 3: Round 25 Runtime Launcher Invariants (STRATA_RDNA23_SPEC unset, --conversation-spill-mib 0, --mtp-vocab 0)
$r25Errors = [System.Collections.Generic.List[string]]::new()

$specUnsetTargets = @(
    @{ Path = "tools\BUILD-CUSTOM-APP.bat"; Pattern = "(?m)^\s*set\s+STRATA_RDNA23_SPEC=\s*$" },
    @{ Path = "tools\SYNC-UPSTREAM-RX7800XT.ps1"; Pattern = "Remove-Item\s+Env:STRATA_RDNA23_SPEC\b" },
    @{ Path = "tools\strata_launch_rx7800xt.ps1"; Pattern = "Remove-Item\s+Env:STRATA_RDNA23_SPEC\b" },
    @{ Path = "tools\strata_launch_qwen4_balanced.ps1"; Pattern = "Remove-Item\s+Env:STRATA_RDNA23_SPEC\b" }
)
foreach ($t in $specUnsetTargets) {
    $full = Join-Path $RepoRoot $t.Path
    if (Test-Path -LiteralPath $full) {
        $raw = Get-Content -LiteralPath $full -Raw -Encoding UTF8
        if ($raw -notmatch $t.Pattern) {
            $r25Errors.Add("$($t.Path) must explicitly unset STRATA_RDNA23_SPEC")
        }
    }
}

$rxLaunchPath = Join-Path $RepoRoot "tools\strata_launch_rx7800xt.ps1"
if (Test-Path -LiteralPath $rxLaunchPath) {
    $rxRaw = Get-Content -LiteralPath $rxLaunchPath -Raw -Encoding UTF8
    if ($rxRaw -notmatch '"--conversation-spill-mib"\s*,\s*"0"' -and $rxRaw -notmatch '--conversation-spill-mib\s+0\b') {
        $r25Errors.Add("tools\strata_launch_rx7800xt.ps1 must enforce '--conversation-spill-mib 0'")
    }
}

$q4BalancedPath = Join-Path $RepoRoot "tools\strata_launch_qwen4_balanced.ps1"
if (Test-Path -LiteralPath $q4BalancedPath) {
    $q4Raw = Get-Content -LiteralPath $q4BalancedPath -Raw -Encoding UTF8
    if ($q4Raw -notmatch '"--mtp-vocab"\s*,\s*"0"' -and $q4Raw -notmatch '--mtp-vocab\s+0\b') {
        $r25Errors.Add("tools\strata_launch_qwen4_balanced.ps1 must enforce '--mtp-vocab 0'")
    }
}

$driveTempUnsetTargets = @(
    @{ Path = "tools\BUILD-CUSTOM-APP.bat"; Pattern = "(?m)^\s*set\s+STRATA_DRIVE_TEMP=\s*$" },
    @{ Path = "tools\SYNC-UPSTREAM-RX7800XT.ps1"; Pattern = "Remove-Item\s+Env:STRATA_DRIVE_TEMP\b" },
    @{ Path = "tools\strata_launch_rx7800xt.ps1"; Pattern = "Remove-Item\s+Env:STRATA_DRIVE_TEMP\b" },
    @{ Path = "tools\strata_launch_qwen4_balanced.ps1"; Pattern = "Remove-Item\s+Env:STRATA_DRIVE_TEMP\b" },
    @{ Path = "tools\launch-strata-desktop-qwen4.bat"; Pattern = "(?m)^\s*set\s+STRATA_DRIVE_TEMP=\s*$" }
)
foreach ($t in $driveTempUnsetTargets) {
    $full = Join-Path $RepoRoot $t.Path
    if (Test-Path -LiteralPath $full) {
        $raw = Get-Content -LiteralPath $full -Raw -Encoding UTF8
        if ($raw -notmatch $t.Pattern) {
            $r25Errors.Add("$($t.Path) must explicitly unset STRATA_DRIVE_TEMP (#7682)")
        }
    }
}

if ($r25Errors.Count -eq 0) {
    Report-Gate "Round25RuntimeInvariants" "PASS" "STRATA_RDNA23_SPEC & STRATA_DRIVE_TEMP unset across scripts, --conversation-spill-mib 0, --mtp-vocab 0 verified"
} else {
    Report-Gate "Round25RuntimeInvariants" "FAIL" ($r25Errors -join "; ")
}

Push-Location $RepoRoot
try {
    # Gate 4: Python unittest
    $pyTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "test_*.py" -File -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" })
    if ($pyTests.Count -gt 0) {
        & $PythonExe -m unittest @pyTests -v
        if ($LASTEXITCODE -eq 0) { Report-Gate "PythonUnittest" "PASS" "$($pyTests.Count) suite(s) in tests/test_*.py passed" }
        else { Report-Gate "PythonUnittest" "FAIL" "python unittest rc=$LASTEXITCODE" }
    } else {
        Report-Gate "PythonUnittest" "FAIL" "No tests/test_*.py found"
    }

    # Gate 5: Node tests
    $mjsTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "*.test.mjs" -File -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" })
    if ($mjsTests.Count -gt 0) {
        & $NodeExe --test @mjsTests
        if ($LASTEXITCODE -eq 0) { Report-Gate "NodeTest" "PASS" "$($mjsTests.Count) suite(s) in tests/*.test.mjs passed" }
        else { Report-Gate "NodeTest" "FAIL" "node --test rc=$LASTEXITCODE" }
    } else {
        Report-Gate "NodeTest" "FAIL" "No tests/*.test.mjs found"
    }

    # Gate 6: strata_guard preflight
    if ($SkipPreflight) {
        Report-Gate "StrataGuardPreflight" "SKIP" "Skipped via -SkipPreflight"
    } else {
        & $PythonExe (Join-Path $RepoRoot "tools\strata_guard.py") preflight
        if ($LASTEXITCODE -eq 0) { Report-Gate "StrataGuardPreflight" "PASS" "preflight passed" }
        else { Report-Gate "StrataGuardPreflight" "FAIL" "strata_guard preflight rc=$LASTEXITCODE" }
    }

    # Gate 7: Validate all 10 tools/patches/*.patch (9/9 clean on v0.2.29 + pre-v0.2.29 fork note) & zero-touch split/inkling2
    $patchCheckPy = @'
import re, subprocess, sys
from pathlib import Path, PurePosixPath

FORBIDDEN_PREFIXES = ("engine/src/split/", "engine/src/inkling2/")
CORE_V0229_PATCHES = frozenset({
    "phase0_rx7800xt_desktop_wiring.patch",
    "phase0_rx7800xt_surgical.patch",
    "rx7800xt_agent_harness_wiring.patch",
    "rx7800xt_hip_dpp_wave32.patch",
    "rx7800xt_k8v4_unstage_dma.patch",
    "rx7800xt_rdna_gr_wddm_opts.patch",
    "rx7800xt_tauri_wiring.patch",
    "rx7800xt_tier0_shared_align.patch",
    "rx7800xt_win11_p0_vmm_gateway.patch",
})
PRE_V0229_FORK_PATCHES = frozenset({
    "rx7800xt_empty0229_think_fence.patch",  # pre-v0.2.29 fork note: already assimilated in v0.2.29
})
EXPECTED_PATCHES = CORE_V0229_PATCHES | PRE_V0229_FORK_PATCHES

patches = sorted(Path("tools/patches").glob("*.patch"))
if not patches:
    print("no tools/patches/*.patch files found", file=sys.stderr)
    sys.exit(1)

errors = []
found_names = {p.name for p in patches}
missing_patches = sorted(EXPECTED_PATCHES - found_names)
extra_patches = sorted(found_names - EXPECTED_PATCHES)
if missing_patches:
    errors.append(f"Missing expected patch(es): {missing_patches}")
if extra_patches:
    errors.append(f"Unexpected patch(es) not in 10-patch manifest: {extra_patches}")

for forbidden in FORBIDDEN_PREFIXES:
    if Path(forbidden.rstrip("/")).exists():
        errors.append(f"Zero-touch violation: forbidden directory '{forbidden}' exists in overlay")

hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
for patch in patches:
    lines = patch.read_text(encoding="utf-8").splitlines()
    if not (any(l.startswith("--- ") for l in lines) and any(l.startswith("+++ ") for l in lines) and any(hunk_re.match(l) for l in lines)):
        errors.append(f"{patch}: missing unified diff headers")
        continue
    proc = subprocess.run(["git", "apply", "--numstat", str(patch)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        errors.append(f"{patch}: git apply --numstat failed: {proc.stderr.strip()}")
        continue
    touched = [r.split("\t", 2)[2] for r in proc.stdout.splitlines() if len(r.split("\t", 2)) == 3]
    for line in lines:
        if line.startswith(("--- ", "+++ ")):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw != "/dev/null":
                touched.append(re.sub(r"^(?:a/|b/|\./)+", "", raw))
        elif line.startswith("diff --git "):
            for tok in line.split()[2:4]:
                touched.append(re.sub(r"^(?:a/|b/|\./)+", "", tok))
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            raw = line.split(" ", 2)[2].strip()
            touched.append(re.sub(r"^(?:a/|b/|\./)+", "", raw))
    if not touched:
        errors.append(f"{patch}: parsed zero touched files")
        continue
    for target in sorted(set(touched)):
        norm = target.lstrip("./")
        if ".." in PurePosixPath(norm).parts:
            errors.append(f"{patch}: path traversal in '{norm}'")
        for forbidden in FORBIDDEN_PREFIXES:
            if norm == forbidden.rstrip("/") or norm.startswith(forbidden):
                errors.append(f"{patch}: touches forbidden path '{norm}' (zero-touch rule: {forbidden})")
if errors:
    print("\n".join(errors), file=sys.stderr)
    sys.exit(1)
print(
    f"validated {len(patches)}/10 patches "
    f"({len(CORE_V0229_PATCHES)}/9 clean on v0.2.29 + pre-v0.2.29 fork note: "
    f"{', '.join(sorted(PRE_V0229_FORK_PATCHES))})"
)
'@
    $patchOut = $patchCheckPy | & $PythonExe -
    if ($LASTEXITCODE -eq 0) {
        Report-Gate "PatchInvariants" "PASS" "$patchOut (0 forbidden paths)"
    } else {
        Report-Gate "PatchInvariants" "FAIL" "tools/patches/*.patch validation failed rc=$LASTEXITCODE"
    }

    # Gate 8: JA/EN i18n parity
    $i18nCheckPy = @'
import json, re, sys
from pathlib import Path

ja_path = Path("app/host/src/locales/rx7800xt-ja.json")
en_path = Path("app/host/src/locales/rx7800xt-en.json")
if not ja_path.is_file() or not en_path.is_file():
    print(f"missing locale file(s): {ja_path}, {en_path}", file=sys.stderr)
    sys.exit(1)

ja = json.loads(ja_path.read_text(encoding="utf-8"))
en = json.loads(en_path.read_text(encoding="utf-8"))

def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.update(flatten(v, key))
            else:
                out[key] = v
    return out

ja_flat = flatten(ja)
en_flat = flatten(en)
errors = []
only_ja = sorted(set(ja_flat) - set(en_flat))
only_en = sorted(set(en_flat) - set(ja_flat))
if only_ja:
    errors.append(f"Keys missing in {en_path}: {only_ja}")
if only_en:
    errors.append(f"Keys missing in {ja_path}: {only_en}")

placeholder_re = re.compile(r"\{\{?[^{}]+\}?\}")
for key in sorted(set(ja_flat) & set(en_flat)):
    jv, ev = ja_flat[key], en_flat[key]
    if type(jv) is not type(ev):
        errors.append(f"Type mismatch for '{key}': ja={type(jv).__name__}, en={type(ev).__name__}")
    elif isinstance(jv, str):
        if not jv.strip() or not ev.strip():
            errors.append(f"Empty translation value for '{key}'")
        if sorted(placeholder_re.findall(jv)) != sorted(placeholder_re.findall(ev)):
            errors.append(f"Placeholder mismatch for '{key}'")

if errors:
    print("\n".join(errors), file=sys.stderr)
    sys.exit(1)
print(f"verified {len(ja_flat)} ja/en keys")
'@
    $i18nOut = $i18nCheckPy | & $PythonExe -
    if ($LASTEXITCODE -eq 0) {
        Report-Gate "I18nParity" "PASS" "$i18nOut"
    } else {
        Report-Gate "I18nParity" "FAIL" "JA/EN i18n parity failed rc=$LASTEXITCODE"
    }

    # Gate 9: Static __shared__ alignment auditor (ROCm/TheRock#10272)
    & $PythonExe (Join-Path $RepoRoot "tools\audit_shared_align.py") --tier0 --fail-on P0
    if ($LASTEXITCODE -eq 0) { Report-Gate "SharedAlignAudit" "PASS" "audit_shared_align.py --tier0 --fail-on P0 passed" }
    else { Report-Gate "SharedAlignAudit" "FAIL" "audit_shared_align.py rc=$LASTEXITCODE" }
} finally {
    Pop-Location
}

if (-not $overallPass) { exit 1 }
exit 0
