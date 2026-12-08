@echo off
setlocal EnableExtensions
chcp 65001 >nul

REM ============================================================================
REM  Strata RX 7800 XT 1クリックカスタムアプリビルドスクリプト (Round 24 P0 準拠)
REM  重要インバリアント:
REM    - GPU_MAX_HW_QUEUES / STRATA_RDNA23_NO_PLE_MMAP は必ず未設定（削除）
REM    - STRATA_HC_Q8=0 / STRATA_HIP_GRAPH=0 / STRATA_HIP_VMM=0 / PAL_DISABLE_SDMA=1 を強制
REM ============================================================================

set GPU_MAX_HW_QUEUES=
set STRATA_RDNA23_NO_PLE_MMAP=
set STRATA_HC_Q8=0
set STRATA_HIP_GRAPH=0
set STRATA_HIP_VMM=0
set STRATA_VERIFY_ASYNC_LAUNCH=0
set PAL_DISABLE_SDMA=1
set STRATA_NO_QWEN4_MEMORY_GUARD=1

set "DRY_RUN=0"

:parse_args
if "%~1"=="" goto after_args
if /I "%~1"=="--dry-run" (
    set "DRY_RUN=1"
    shift
    goto parse_args
)
if /I "%~1"=="-h" goto show_help
if /I "%~1"=="--help" goto show_help
echo [エラー] 不明な引数です: %~1
echo 使い方: BUILD-CUSTOM-APP.bat [--dry-run]
exit /b 1

:show_help
echo 使い方: BUILD-CUSTOM-APP.bat [--dry-run]
exit /b 0

:after_args
set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%.." >nul 2>&1
if errorlevel 1 (
    echo [エラー] リポジトリのルートフォルダへ移動できませんでした。
    exit /b 1
)
set "REPO_ROOT=%CD%"

echo [1/3] ビルドに必要なツールの確認中...
node --version >nul 2>&1
if errorlevel 1 (
    echo [エラー] Node.js ^(node^) が見つかりません。https://nodejs.org/ から LTS 版をインストールしてください。
    goto fail
)
call npm --version >nul 2>&1
if errorlevel 1 (
    echo [エラー] npm が見つかりません。Node.js LTS 版を再インストールしてください。
    goto fail
)
cargo --version >nul 2>&1
if errorlevel 1 (
    echo [エラー] Rust の cargo が見つかりません。https://rustup.rs/ からインストールしてください。
    goto fail
)
rustc --version >nul 2>&1
if errorlevel 1 (
    echo [エラー] Rust コンパイラ ^(rustc^) が見つかりません。https://rustup.rs/ からインストールしてください。
    goto fail
)

echo [2/3] フロントエンド UI をビルドします...
if "%DRY_RUN%"=="1" (
    echo [DRY-RUN] npm --prefix app\desktop run build:ui
) else (
    call npm --prefix app\desktop run build:ui
    if errorlevel 1 (
        echo [エラー] UI のビルドに失敗しました。
        goto fail
    )
)

echo [3/3] RX 7800 XT カスタムデスクトップアプリをビルドします...
if "%DRY_RUN%"=="1" (
    echo [DRY-RUN] cargo build --manifest-path app\desktop\src-tauri\Cargo.toml --release --features rx7800xt-custom
) else (
    cargo build --manifest-path app\desktop\src-tauri\Cargo.toml --release --features rx7800xt-custom
    if errorlevel 1 (
        echo [エラー] Rust/Tauri のビルドに失敗しました。
        goto fail
    )
)

echo [完了] ビルド処理が正常に終了しました。
popd
exit /b 0

:fail
popd
exit /b 1
