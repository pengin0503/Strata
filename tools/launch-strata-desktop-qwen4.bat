@echo off
setlocal
REM Strata Desktop Launcher for Qwen4-35B-A3B on RX 7800 XT (v0.2.29 P0 hardened)
REM Caps: 14.50 GiB VRAM (14848 MiB) / 25.50 GiB RAM (--conversation-cache-min-free-mib 6656), strict 0-SSD
REM Hard invariants: NEVER set GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_RDNA23_NO_PLE_MMAP,
REM STRATA_RDNA23_SPEC, STRATA_DRIVE_TEMP (#7682), or blocked PR #8737 MTP flags.
REM Supports -DryRun / -WhatIf (forwarded via %*).
set GPU_MAX_HW_QUEUES=
set HSA_OVERRIDE_GFX_VERSION=
set STRATA_RDNA23_NO_PLE_MMAP=
set STRATA_RDNA23_SPEC=
set STRATA_DRIVE_TEMP=
set STRATA_MTP_COND_GRAPH=
set STRATA_MTP_DUAL_STREAM=
set STRATA_MTP_FAST_PROB_SAMPLE=
set HIP_VISIBLE_DEVICES=0
set STRATA_HC_Q8=0
set STRATA_HIP_GRAPH=0
set STRATA_Q4_GRAPH=0
set STRATA_HIP_VMM=0
set STRATA_VERIFY_ASYNC_LAUNCH=0
set PAL_DISABLE_SDMA=1
set STRATA_NO_QWEN4_MEMORY_GUARD=1
set STRATA_PLE_RAM_NOPIN=1
set STRATA_GATEWAY_HEADERS_TIMEOUT_MS=900000

if exist "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin" (
    set "PATH=K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin;K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_libraries_custom\bin;%PATH%"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0strata_launch_qwen4_balanced.ps1" %*
endlocal
