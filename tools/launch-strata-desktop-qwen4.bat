@echo off
setlocal
REM Strata Desktop Launcher for Qwen4-35B-A3B on RX 7800 XT (Round 24 P0 hardened)
REM Hard invariants: NEVER set GPU_MAX_HW_QUEUES (=1 -38% p16k; =6 TheRock #9306 hang) or STRATA_RDNA23_NO_PLE_MMAP (SSD fallback)
set GPU_MAX_HW_QUEUES=
set STRATA_RDNA23_NO_PLE_MMAP=
set STRATA_RDNA23_SPEC=
set STRATA_DRIVE_TEMP=
set HIP_VISIBLE_DEVICES=0
set STRATA_HC_Q8=0
set STRATA_HIP_GRAPH=0
set STRATA_Q4_GRAPH=0
set STRATA_HIP_VMM=0
set STRATA_VERIFY_ASYNC_LAUNCH=0
set PAL_DISABLE_SDMA=1
set STRATA_NO_QWEN4_MEMORY_GUARD=1
set STRATA_GATEWAY_HEADERS_TIMEOUT_MS=900000

if exist "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin" (
    set "PATH=K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin;K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_libraries_custom\bin;%PATH%"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0strata_launch_qwen4_balanced.ps1" %*
endlocal
