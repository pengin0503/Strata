---
name: win11-build
description: Build strata.exe or strata-q4-lite.exe on Windows 11 with TheRock ROCm 10.2 (K:\Strata\.rocm-win) and Ninja without DLL or mt.exe errors.
---

# Windows 11 ROCm 10.2 Build Procedure (`gfx1101`)

Use this when building or rebuilding `strata.exe` or `strata-q4-lite.exe` on `K:\Strata`.

## 1. Environment Setup (PowerShell)
Always prepend the ROCm SDK DLL directories (prevents `0xC06D007E` delay-load crash) and Windows SDK `mt.exe` directory (needed by `ninja`):

```powershell
$rocmDevel = "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin"
$rocmCore  = "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin"
$mtDir = (Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\mt.exe" | Sort-Object FullName -Descending | Select-Object -First 1).DirectoryName
$env:PATH = "$rocmDevel;$rocmCore;$mtDir;$env:PATH"
```

## 2. Incremental Build Commands
- **Primary engine (`strata.exe`):**
  ```powershell
  cmake --build K:\Strata\build-gfx1101-verify --target strata --parallel
  ```
- **Standalone q4-lite (`strata-q4-lite.exe`):**
  ```powershell
  cmake --build K:\Strata\build-q4lite-standalone --target strata-q4-lite --parallel
  ```

## 3. Quick Troubleshooting
- **`0xC06D007E` at launch:** `_rocm_sdk_devel\bin` or `_rocm_sdk_core\bin` is missing from `PATH`.
- **`mt.exe` not found in Ninja:** Confirm `$mtDir` resolved to a valid Windows 10/11 SDK `x64` bin folder.
- **Clang HIP + MSVC `<utility>` collision:** Replace `std::min`/`std::max` on `int64_t` in `.cu` files with explicit ternary or local helpers.
