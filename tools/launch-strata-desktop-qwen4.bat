@echo off
setlocal
title Strata Desktop (Qwen4-35B-A3B w7_base)

REM Wave 7 mainline (w7_base) environment switches for RX 7800 XT (gfx1101)
set STRATA_WMMA_GEMM=1
set STRATA_GDN_CHUNKED=1
set STRATA_VERIFY_DEVICE_HITS=1
set STRATA_GDN_FUSE_GFX11=1
set STRATA_WMMA_GEMM_V2=1
set STRATA_QSA_PREFILL_FUSE_GFX11=1
set STRATA_GR_Q8_DOWN_MODE=2
set STRATA_GR_Q8_UP_MODE=2
set STRATA_VERIFY_QDEDUP=1
set STRATA_WMMA_UNSLOTH=1
set STRATA_L2_PF=1

REM Ensure ROCm runtime DLLs are on PATH for the custom gfx1101 build
set "PATH=K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin;K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_libraries\bin;%PATH%"

set "STRATA_DESKTOP=%LOCALAPPDATA%\Programs\Strata\strata-desktop.exe"
if not exist "%STRATA_DESKTOP%" (
  echo [ERROR] strata-desktop.exe not found at "%STRATA_DESKTOP%"
  pause
  exit /b 1
)

start "" "%STRATA_DESKTOP%"
endlocal
