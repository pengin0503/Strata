@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

REM ============================================================================
REM  Strata RX 7800 XT 1クリックカスタムアプリビルドスクリプト (Round 25-28 準拠)
REM  対象環境: Ryzen 7 9700X (Zen 5) + RX 7800 XT (gfx1101) / Windows 11
REM  重要インバリアント:
REM    - GPU_MAX_HW_QUEUES / STRATA_RDNA23_NO_PLE_MMAP / STRATA_RDNA23_SPEC / STRATA_DRIVE_TEMP は必ず未設定（削除）
REM    - STRATA_HC_Q8=0 / STRATA_HIP_GRAPH=0 / STRATA_Q4_GRAPH=0 / STRATA_HIP_VMM=0 / PAL_DISABLE_SDMA=1 を強制
REM    - Engine CMake: CXX-only -march=znver5, STRATA_PORTABLE=OFF, STRATA_BUILD_TESTS=OFF,
REM      CMAKE_HIP_ARCHITECTURES=gfx1101
REM    - 禁止フラグ (-mwavefrontsize64, global -ffast-math, -amdgpu-early-inline-all=true,
REM      global amdgpu-waves-per-eu, gfx11-generic) を環境変数から検出した場合は即座に失敗
REM ============================================================================

set GPU_MAX_HW_QUEUES=
set STRATA_RDNA23_NO_PLE_MMAP=
set STRATA_RDNA23_SPEC=
set STRATA_DRIVE_TEMP=
set STRATA_HC_Q8=0
set STRATA_HIP_GRAPH=0
set STRATA_Q4_GRAPH=0
set STRATA_HIP_VMM=0
set STRATA_VERIFY_ASYNC_LAUNCH=0
set PAL_DISABLE_SDMA=1
set STRATA_NO_QWEN4_MEMORY_GUARD=1
set STRATA_GATEWAY_HEADERS_TIMEOUT_MS=900000

REM Round 25 Track 7 canonical engine build invariants (CXX-only -march=znver5, gfx1101)
set "STRATA_CMAKE_CXX_FLAGS=-march=znver5"
set "STRATA_ENGINE_BUILD_DIR=engine\build-rx7800xt"

set "DRY_RUN=0"
set "BUILD_ENGINE=0"

:parse_args
if "%~1"=="" goto after_args
if /I "%~1"=="--dry-run" (
    set "DRY_RUN=1"
    shift
    goto parse_args
)
if /I "%~1"=="--build-engine" (
    set "BUILD_ENGINE=1"
    shift
    goto parse_args
)
if /I "%~1"=="-h" goto show_help
if /I "%~1"=="--help" goto show_help
echo [エラー] 不明な引数です: %~1
echo 使い方: BUILD-CUSTOM-APP.bat [--dry-run] [--build-engine]
exit /b 1

:show_help
echo 使い方: BUILD-CUSTOM-APP.bat [--dry-run] [--build-engine]
echo   --dry-run       コマンドを実行せず内容のみ表示します
echo   --build-engine  engine/CMakeLists.txt を Zen 5 (CXX-only -march=znver5) + gfx1101 でビルドします
exit /b 0

:after_args
REM Validate inherited compiler/HIP environment variables against Round 25 Track 7 denylist
for %%V in (CFLAGS CXXFLAGS HIPFLAGS CMAKE_C_FLAGS CMAKE_CXX_FLAGS CMAKE_HIP_FLAGS CMAKE_HIP_ARCHITECTURES AMDGPU_TARGETS GPU_TARGETS) do (
    call :check_forbidden_env %%V
    if errorlevel 1 exit /b 1
)
for %%V in (HIPFLAGS CMAKE_HIP_FLAGS) do (
    call :check_hip_no_march %%V
    if errorlevel 1 exit /b 1
)

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%.." >nul 2>&1
if errorlevel 1 (
    echo [エラー] リポジトリのルートフォルダへ移動できませんでした。
    exit /b 1
)
set "REPO_ROOT=%CD%"

echo [1/4] ビルドに必要なツールと Round 25 Track 7 フラグを確認中...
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

echo [2/4] C++ / HIP エンジンビルド (Zen 5 CXX-only -march=znver5 / gfx1101)...
if "%BUILD_ENGINE%"=="1" (
    cmake --version >nul 2>&1
    if errorlevel 1 (
        echo [エラー] CMake が見つかりません。CMake をインストールして PATH に追加してください。
        goto fail
    )
    if "%DRY_RUN%"=="1" (
        echo [DRY-RUN] cmake -S engine -B "%STRATA_ENGINE_BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_PORTABLE=OFF -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS="%STRATA_CMAKE_CXX_FLAGS%"
        echo [DRY-RUN] cmake --build "%STRATA_ENGINE_BUILD_DIR%" --config Release --target strata
    ) else (
        cmake -S engine -B "%STRATA_ENGINE_BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_PORTABLE=OFF -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS="%STRATA_CMAKE_CXX_FLAGS%"
        if errorlevel 1 (
            echo [エラー] CMake の構成に失敗しました。
            goto fail
        )
        cmake --build "%STRATA_ENGINE_BUILD_DIR%" --config Release --target strata
        if errorlevel 1 (
            echo [エラー] strata エンジンのビルドに失敗しました。
            goto fail
        )
    )
) else (
    echo [INFO] --build-engine 未指定のためエンジンビルドをスキップします（標準フラグ: CXX-only -march=znver5, -DCMAKE_HIP_ARCHITECTURES=gfx1101, -DSTRATA_PORTABLE=OFF, -DSTRATA_BUILD_TESTS=OFF）。
)

echo [3/4] フロントエンド UI をビルドします...
if "%DRY_RUN%"=="1" (
    echo [DRY-RUN] npm --prefix app\desktop run build:ui
) else (
    call npm --prefix app\desktop run build:ui
    if errorlevel 1 (
        echo [エラー] UI のビルドに失敗しました。
        goto fail
    )
)

echo [4/4] RX 7800 XT カスタムデスクトップアプリをビルドします...
findstr /C:"rx7800xt-custom" app\desktop\src-tauri\Cargo.toml >nul 2>&1
if errorlevel 1 (
    if "%DRY_RUN%"=="1" (
        echo [DRY-RUN][WARN] app\desktop\src-tauri\Cargo.toml に rx7800xt-custom feature が未定義です。先に tools\patches\rx7800xt_tauri_wiring.patch を適用してください。
    ) else (
        echo [エラー] app\desktop\src-tauri\Cargo.toml に rx7800xt-custom feature が見つかりません。先に tools\patches\rx7800xt_tauri_wiring.patch を適用してください。
        goto fail
    )
)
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

:check_forbidden_env
set "_ENV_NAME=%~1"
set "_ENV_VAL=!%_ENV_NAME%!"
if not defined _ENV_VAL exit /b 0
for %%F in (-mwavefrontsize64 -ffast-math -amdgpu-early-inline-all=true amdgpu-waves-per-eu gfx11-generic) do (
    echo !_ENV_VAL!| findstr /I /C:"%%F" >nul
    if not errorlevel 1 (
        echo [エラー] Round 25 Track 7 禁止フラグ "%%F" が環境変数 %_ENV_NAME% に含まれています。削除してから再実行してください。
        exit /b 1
    )
)
exit /b 0

:check_hip_no_march
set "_HIP_NAME=%~1"
set "_HIP_VAL=!%_HIP_NAME%!"
if not defined _HIP_VAL exit /b 0
echo !_HIP_VAL!| findstr /I /C:"-march=" >nul
if not errorlevel 1 (
    echo [エラー] -march= は CXX 専用です。HIP 環境変数 %_HIP_NAME% から削除してください。
    exit /b 1
)
exit /b 0

:fail
popd
exit /b 1
