<#
.SYNOPSIS
    RX 7800 XT 向け Strata 安全アップストリーム同期スクリプト（非プログラマ向け・ブループリント §6.4 / Round 24-28 準拠）
.DESCRIPTION
    以下の 5 ステップを順番に実行し、問題が起きた場合は 1 行のロールバックコマンドを表示します。
      1. 現在のブランチを backup/pre-sync-YYYYMMDD-HHmm タグで保護
      2. sync/upstream-YYYYMMDD 作業ブランチへ切替＋git fetch & 安全マージ確認
      3. tools/audit_shared_align.py --tier0 --fail-on P0 ＆ tools/strata_guard.py audit-spills（存在確認付き）
      4. tests/rx7800xt-*.test.mjs & BUILD-CUSTOM-APP.bat 呼び出し（-SkipBuild で省略可、-BuildEngine でエンジン再ビルド）
      5. .\tools\ci_phase0_invariants.ps1 -AutoEnforceEnv 実行＋失敗時の 1 行ロールバックコマンド表示

    重要インバリアント（Round 24-28 更新済み）:
      - GPU_MAX_HW_QUEUES / STRATA_RDNA23_NO_PLE_MMAP / STRATA_RDNA23_SPEC / STRATA_DRIVE_TEMP は常に未設定（削除）を維持
      - STRATA_HC_Q8=0 / STRATA_HIP_GRAPH=0 / STRATA_Q4_GRAPH=0 / STRATA_HIP_VMM=0 / STRATA_VERIFY_ASYNC_LAUNCH=0 / PAL_DISABLE_SDMA=1 / STRATA_NO_QWEN4_MEMORY_GUARD=1 を強制
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$UpstreamRemote = "upstream",
    [string]$UpstreamBranch = "main",
    [switch]$SkipBuild,
    [switch]$BuildEngine
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_NO_PLE_MMAP -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_RDNA23_SPEC -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_DRIVE_TEMP -ErrorAction SilentlyContinue
$env:STRATA_HC_Q8 = "0"
$env:STRATA_HIP_GRAPH = "0"
$env:STRATA_Q4_GRAPH = "0"
$env:STRATA_HIP_VMM = "0"
$env:STRATA_VERIFY_ASYNC_LAUNCH = "0"
$env:PAL_DISABLE_SDMA = "1"
$env:STRATA_NO_QWEN4_MEMORY_GUARD = "1"
$env:STRATA_GATEWAY_HEADERS_TIMEOUT_MS = "900000"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Timestamp = Get-Date -Format "yyyyMMdd-HHmm"
$DateStamp = Get-Date -Format "yyyyMMdd"
$BackupTag = "backup/pre-sync-$Timestamp"
$SyncBranch = "sync/upstream-$DateStamp"
$OriginalBranch = ""
$OriginalCommit = ""
$BackupTagCreated = $false

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " $Message" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
}

function Write-Info([string]$Message) { Write-Host "[INFO] $Message" -ForegroundColor Gray }
function Write-WarnMsg([string]$Message) { Write-Host "[WARN] $Message" -ForegroundColor Yellow }

function Show-RollbackCommand {
    Write-Host ""
    Write-Host "同期処理が中断されました。元の安全な状態に戻すには以下を実行してください:" -ForegroundColor Red
    if ($DryRun) {
        Write-Host "  (DryRun モードのため、リポジトリへの変更は行われていません)" -ForegroundColor Yellow
        return
    }
    $targetRef = if ($BackupTagCreated) { $BackupTag } elseif ($OriginalCommit) { $OriginalCommit } else { "HEAD" }
    $targetBranch = if ($OriginalBranch -and $OriginalBranch -ne "HEAD") { $OriginalBranch } else { $targetRef }
    $rollbackCmd = "git merge --abort 2>`$null; git checkout $targetBranch; git reset --hard $targetRef"
    Write-Host "  $rollbackCmd" -ForegroundColor White -BackgroundColor DarkRed
}

function Invoke-CheckedCommand([string]$FilePath, [string[]]$Arguments, [string]$Description) {
    $displayCmd = "$FilePath " + ($Arguments -join " ")
    if ($DryRun) {
        Write-Host "[DRY-RUN] $displayCmd" -ForegroundColor Magenta
        return
    }
    Write-Info "実行中: $displayCmd"
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Description に失敗しました (終了コード: $LASTEXITCODE)" }
}

Push-Location $RepoRoot
try {
    Write-Host "Strata RX 7800 XT 安全アップストリーム同期を開始します" -ForegroundColor Green
    Write-Info "環境インバリアント: GPU_MAX_HW_QUEUES/NO_PLE_MMAP/RDNA23_SPEC/DRIVE_TEMP=<未設定>, STRATA_HC_Q8=$env:STRATA_HC_Q8, STRATA_HIP_GRAPH=$env:STRATA_HIP_GRAPH, STRATA_Q4_GRAPH=$env:STRATA_Q4_GRAPH, STRATA_HIP_VMM=$env:STRATA_HIP_VMM, PAL_DISABLE_SDMA=$env:PAL_DISABLE_SDMA"

    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git が見つかりません。Git for Windows をインストールして再度実行してください。"
    }
    $OriginalBranch = (git rev-parse --abbrev-ref HEAD).Trim()
    $OriginalCommit = (git rev-parse --short HEAD).Trim()

    $dirtyStatus = git status --porcelain
    if ($dirtyStatus -and -not $DryRun) {
        throw "未コミットの変更が残っています。先にコミットまたは 'git stash' で退避してから再実行してください。"
    }

    Write-Step "[1/5] バックアップタグを作成して現在の状態を保護します ($BackupTag)"
    Invoke-CheckedCommand "git" @("tag", "-a", $BackupTag, "-m", "Pre-sync safety backup from $OriginalBranch ($OriginalCommit)") "バックアップタグ作成"
    if (-not $DryRun) { $BackupTagCreated = $true }

    Write-Step "[2/5] 作業ブランチ $SyncBranch へ切替し、$UpstreamRemote/$UpstreamBranch を安全にマージします"
    & git remote get-url $UpstreamRemote 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0 -and -not $DryRun) {
        throw "リモート '$UpstreamRemote' が設定されていません。'git remote add $UpstreamRemote <URL>' を実行してください。"
    }
    Invoke-CheckedCommand "git" @("fetch", $UpstreamRemote, $UpstreamBranch) "upstream fetch"
    & git show-ref --verify --quiet "refs/heads/$SyncBranch"
    if ($LASTEXITCODE -eq 0) {
        Invoke-CheckedCommand "git" @("checkout", $SyncBranch) "既存同期ブランチ切替"
    } else {
        Invoke-CheckedCommand "git" @("checkout", "-b", $SyncBranch) "同期ブランチ作成"
    }
    Invoke-CheckedCommand "git" @("merge", "--no-ff", "--no-edit", "$UpstreamRemote/$UpstreamBranch") "安全マージ"

    Write-Step "[3/5] 共有メモリ16Bアラインメント監査 (TheRock#10272) ＆ strata_guard.py スピル監査を実行します"
    $PythonCmd = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } elseif (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { $null }
    $AlignScript = Join-Path $RepoRoot "tools\audit_shared_align.py"
    $EngineSrc = Join-Path $RepoRoot "engine\src"
    if ((Test-Path $AlignScript) -and (Test-Path $EngineSrc) -and $PythonCmd) {
        if ($PythonCmd -eq "py") {
            Invoke-CheckedCommand "py" @("-3", "tools/audit_shared_align.py", "engine/src", "--tier0", "--fail-on", "P0") "TheRock#10272 Tier-0 アラインメント監査"
        } else {
            Invoke-CheckedCommand "python" @("tools/audit_shared_align.py", "engine/src", "--tier0", "--fail-on", "P0") "TheRock#10272 Tier-0 アラインメント監査"
        }
    } else {
        Write-WarnMsg "engine/src または audit_shared_align.py が未検出のためアラインメント監査をスキップしました。"
    }

    $GuardScript = Join-Path $RepoRoot "tools\strata_guard.py"
    if (Test-Path $GuardScript) {
        if (-not $PythonCmd) { throw "Python 3 が見つかりません。" }
        $ReadelfCmd = Get-Command llvm-readelf -ErrorAction SilentlyContinue
        $BinaryCandidates = @(
            (Join-Path $RepoRoot "engine\build-rx7800xt\strata.exe"),
            (Join-Path $RepoRoot "engine\build-rx7800xt\Release\strata.exe"),
            (Join-Path $RepoRoot "build\Release\strata.exe"),
            (Join-Path $RepoRoot "build\strata.exe"),
            (Join-Path $RepoRoot "engine\build\Release\strata.exe")
        )
        $TargetBin = $BinaryCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
        if ($ReadelfCmd -and $TargetBin) {
            if ($DryRun) {
                Write-Host "[DRY-RUN] llvm-readelf --notes $TargetBin | $PythonCmd tools/strata_guard.py audit-spills" -ForegroundColor Magenta
            } else {
                Write-Info "実行中: llvm-readelf --notes $TargetBin | $PythonCmd tools/strata_guard.py audit-spills"
                $notes = & $ReadelfCmd.Source --notes $TargetBin
                if ($LASTEXITCODE -ne 0) { throw "llvm-readelf --notes に失敗しました (終了コード: $LASTEXITCODE)" }
                if ($PythonCmd -eq "py") {
                    $notes | & py -3 tools/strata_guard.py audit-spills
                } else {
                    $notes | & python tools/strata_guard.py audit-spills
                }
                if ($LASTEXITCODE -ne 0) { throw "strata_guard.py audit-spills に失敗しました (終了コード: $LASTEXITCODE)" }
            }
        } else {
            Write-WarnMsg "ビルド済みバイナリまたは llvm-readelf が未検出のためスピル監査をスキップしました（ビルド後に再実行可能）。"
        }
    } else {
        Write-WarnMsg "tools/strata_guard.py が見つからないためスキップしました。"
    }

    # v0.2.29 Dec-7 MTP pin, drafting refresh CLI, and PR #8754 (--mtp-draft-vocab) audit
    $Q4FamilyPy = Join-Path $RepoRoot "terminal\strata_control\qwen4_family.py"
    if (Test-Path $Q4FamilyPy) {
        if (Select-String -Path $Q4FamilyPy -Pattern "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248" -Quiet) {
            Write-Info "[MTP] Dec-7 Qwen4 MTP sidecar pin (33251c4b) verified in qwen4_family.py."
        } else {
            Write-WarnMsg "[MTP] qwen4_family.py does not yet pin Dec-7 MTP sidecar SHA 33251c4b (v0.2.29 / 7b0dae064f)."
        }
    }
    $DraftingCmdPy = Join-Path $RepoRoot "terminal\strata_cli\drafting_cmd.py"
    if (Test-Path $DraftingCmdPy) {
        if (Select-String -Path $DraftingCmdPy -Pattern 'add_parser\("refresh"' -Quiet) {
            Write-Info "[MTP] 'strata drafting refresh --config FILE [--check]' verified (bd36db2e13)."
        } else {
            Write-WarnMsg "[MTP] 'strata drafting refresh' subcommand missing in drafting_cmd.py."
        }
    }
    $Q4KindPy = Join-Path $RepoRoot "terminal\serve\qwen4_kind.py"
    if (Test-Path $Q4KindPy) {
        if (Select-String -Path $Q4KindPy -Pattern "persons_draft_vocab" -Quiet) {
            Write-Info "[PR #8754] serve/qwen4_kind.py preserves hand-set --mtp-draft-vocab for Qwen4 GGUF builds."
        } else {
            Write-WarnMsg "[Issue #8752 / PR #8754] serve/qwen4_kind.py still drops --mtp-draft-vocab when drafting='off'."
        }
    }

    Write-Step "[4/5] Node テストおよびカスタムアプリビルドを実行します"
    $RxNodeTests = @(Get-ChildItem -Path (Join-Path $RepoRoot "tests") -Filter "rx7800xt-*.test.mjs" -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    if ($RxNodeTests.Count -gt 0 -and (Get-Command node -ErrorAction SilentlyContinue)) {
        Invoke-CheckedCommand "node" (@("--test") + $RxNodeTests) "RX 7800 XT Node テスト"
    } else {
        Write-WarnMsg "tests/rx7800xt-*.test.mjs または node が未検出のため Node テストをスキップしました。"
    }
    if ($SkipBuild) {
        Write-WarnMsg "-SkipBuild 指定のため BUILD-CUSTOM-APP.bat を省略しました。"
    } else {
        $BuildBat = Join-Path $RepoRoot "tools\BUILD-CUSTOM-APP.bat"
        if (-not (Test-Path $BuildBat)) { throw "tools\BUILD-CUSTOM-APP.bat が見つかりません。" }
        $buildArgs = @("/c", $BuildBat)
        if ($BuildEngine) { $buildArgs += "--build-engine" }
        if ($DryRun) { $buildArgs += "--dry-run" }
        Invoke-CheckedCommand "cmd.exe" $buildArgs "BUILD-CUSTOM-APP.bat"
    }

    Write-Step "[5/5] Phase 0 インバリアント検証を実行します"
    $CiScript = Join-Path $RepoRoot "tools\ci_phase0_invariants.ps1"
    if (-not (Test-Path $CiScript)) { throw "tools\ci_phase0_invariants.ps1 が見つかりません。" }
    if ($DryRun) {
        Write-Host "[DRY-RUN] .\tools\ci_phase0_invariants.ps1 -AutoEnforceEnv" -ForegroundColor Magenta
    } else {
        & $CiScript -AutoEnforceEnv
        if ($LASTEXITCODE -ne 0) { throw "ci_phase0_invariants.ps1 -AutoEnforceEnv に失敗しました (終了コード: $LASTEXITCODE)" }
    }

    Write-Host "[完了] 全 5 ステップの安全同期と検証が正常に完了しました！" -ForegroundColor Green
}
catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    Show-RollbackCommand
    exit 1
}
finally {
    Pop-Location
}
