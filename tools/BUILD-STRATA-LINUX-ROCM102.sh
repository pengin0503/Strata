#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Ubuntu 24.04.5 LTS + apt ROCm 10.2 (gfx1101) Build & Verify Script
# Builds HIP/ROCm gfx1101 ONLY (never CUDA, SYCL, or Metal).
# Default mode is --dry-run (hardware-free). Pass --execute on Ubuntu ~/Strata.
# ==============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

BUILD_DIR="${REPO_ROOT}/build-rocm102-gfx1101"
BUILD_TYPE="Release"
JOBS="$(nproc 2>/dev/null || echo 8)"
DRY_RUN=1
CLEAN=0
USE_CCACHE=1
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

unset HSA_OVERRIDE_GFX_VERSION
unset GPU_MAX_HW_QUEUES

usage() {
  cat <<'EOF'
Usage: tools/BUILD-STRATA-LINUX-ROCM102.sh [OPTIONS]

Configures and builds Strata for AMD Radeon RX 7800 XT (gfx1101) on Ubuntu
24.04.5 LTS using apt ROCm 10.2 packages (amdrocm10.2-gfx1101).

Options:
  --build-dir <path>   Build directory (default: <repo>/build-rocm102-gfx1101)
  --jobs <int>         Parallel build jobs (default: nproc)
  --clean              Remove build directory before configuring
  --no-ccache          Disable ccache launcher
  --dry-run            Print planned cmake/build commands (default)
  --execute            Execute CMake configure + build
  --help, -h           Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --build-dir=*) BUILD_DIR="${1#*=}"; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --jobs=*) JOBS="${1#*=}"; shift ;;
    --clean) CLEAN=1; shift ;;
    --no-ccache) USE_CCACHE=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --execute) DRY_RUN=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

CMAKE_ARGS=(
  -S "${REPO_ROOT}/engine"
  -B "${BUILD_DIR}"
  -G Ninja
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  -DGGML_HIP=ON
  -DAMDGPU_TARGETS=gfx1101
  -DGPU_TARGETS=gfx1101
  -DGGML_CUDA=OFF
  -DGGML_SYCL=OFF
  -DGGML_METAL=OFF
  -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
)

if [[ "${USE_CCACHE}" -eq 1 ]]; then
  CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

printf '[INFO] Strata Linux ROCm 10.2 Build | Arch=gfx1101 | BuildDir=%s | Jobs=%s | Mode=%s\n' \
  "${BUILD_DIR}" "${JOBS}" "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo EXECUTE)"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  [[ "${CLEAN}" -eq 1 ]] && printf '[DRY-RUN] rm -rf "%s"\n' "${BUILD_DIR}"
  printf '[DRY-RUN] cmake'
  printf ' %q' "${CMAKE_ARGS[@]}"
  printf '\n'
  printf '[DRY-RUN] cmake --build "%s" -j "%s"\n' "${BUILD_DIR}" "${JOBS}"
  printf '[PASS] Build dry-run complete (gfx1101 only)\n'
  exit 0
fi

[[ "${CLEAN}" -eq 1 ]] && rm -rf "${BUILD_DIR}"
cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j "${JOBS}"
printf '[PASS] Strata ROCm 10.2 gfx1101 build complete in %s\n' "${BUILD_DIR}"
