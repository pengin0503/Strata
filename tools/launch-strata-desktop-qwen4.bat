@echo off
setlocal
REM Strata Desktop Launcher for Qwen4-35B-A3B on RX 7800 XT (Wave 16-25 mainline)
REM Wave 16-24 invariant: NEVER set GPU_MAX_HW_QUEUES=1 (-38% 16K prefill) or 6 (TheRock #9306 hang)
set GPU_MAX_HW_QUEUES=
set HIP_VISIBLE_DEVICES=0
REM Hard RX 7800 XT invariants: STRATA_HC_Q8=0 (#8345 RDNA3 quality guard) & STRATA_HIP_GRAPH=0 (trunk eager)
set STRATA_HC_Q8=0
set STRATA_HIP_GRAPH=0

if exist "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin" (
    set "PATH=K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin;K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_libraries_custom\bin;%PATH%"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0LAUNCH-QWEN4-BALANCED.ps1" %*
endlocal
