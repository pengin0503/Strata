// engine/include/strata/core/win11_rt_priority.hpp
// Opt-in Windows 11 process + WDDM GPU scheduling priority helper (PR #10 Wave 5, default-OFF).
// - STRATA_WIN11_RT_OPT=1: raises CPU process priority to HIGH_PRIORITY_CLASS (no admin required)
// - STRATA_WIN_GPU_PRIO=high|above_normal: dynamically resolves D3DKMTSetProcessSchedulingPriorityClass
//   from gdi32.dll (works alongside mandatory GPU_MAX_HW_QUEUES=1 on RX 7800 XT gfx1101).
// Safe no-op on non-Windows platforms. Zero link-time library dependencies.
#pragma once

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace strata::core {

struct Win11RtPriorityResult {
    bool cpu_priority_set = false;
    bool gpu_priority_set = false;
    int gpu_priority_class = -1;
};

#if defined(_WIN32)
enum class D3dkmtPriorityClass : int {
    Idle = 0,
    BelowNormal = 1,
    Normal = 2,
    AboveNormal = 3,
    High = 4,
    Realtime = 5,
};

inline bool set_wddm_gpu_priority(D3dkmtPriorityClass prio) noexcept {
    using Fn = long(__stdcall*)(HANDLE, int);
    HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
    if (!gdi) gdi = LoadLibraryW(L"gdi32.dll");
    if (!gdi) return false;
    auto fn = reinterpret_cast<Fn>(GetProcAddress(gdi, "D3DKMTSetProcessSchedulingPriorityClass"));
    if (!fn) return false;
    const long status = fn(GetCurrentProcess(), static_cast<int>(prio));
    return status == 0;  // STATUS_SUCCESS
}
#endif

inline Win11RtPriorityResult apply_win11_rt_priority_from_env() noexcept {
    Win11RtPriorityResult res{};
#if defined(_WIN32)
    const char* rt_env = std::getenv("STRATA_WIN11_RT_OPT");
    if (rt_env && rt_env[0] == '1') {
        res.cpu_priority_set = (SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) != 0);
    }
    const char* gpu_env = std::getenv("STRATA_WIN_GPU_PRIO");
    if (gpu_env && gpu_env[0] != '\0') {
        D3dkmtPriorityClass prio = D3dkmtPriorityClass::Normal;
        bool want = false;
        if (std::strcmp(gpu_env, "high") == 0 || std::strcmp(gpu_env, "HIGH") == 0 || gpu_env[0] == '1') {
            prio = D3dkmtPriorityClass::High;
            want = true;
        } else if (std::strcmp(gpu_env, "above_normal") == 0) {
            prio = D3dkmtPriorityClass::AboveNormal;
            want = true;
        }
        if (want) {
            res.gpu_priority_set = set_wddm_gpu_priority(prio);
            if (res.gpu_priority_set) res.gpu_priority_class = static_cast<int>(prio);
        }
    }
#endif
    return res;
}

}  // namespace strata::core
