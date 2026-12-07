#!/usr/bin/env bash
# ==============================================================================
# BUILD-AND-TUNE-GEMMA4-ROCM102-LINUX.sh
# Turnkey Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (gfx1101 / RX 7800 XT)
# Build & hipBLASLt 1.5.0 Offline GEMM Tuner for Gemma 4 (26B-A4B, 12B, E4B, E2B).
# ==============================================================================
set -euo pipefail

MODE="all"
LLAMA_DIR="${LLAMA_CPP_DIR:-../llama.cpp}"
BUILD_DIR="build-rocm102-gemma4"
OUT_FILE="gemma4_gfx1101_rocm102.txt"
JOBS="8"
USE_STREAM_K=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: BUILD-AND-TUNE-GEMMA4-ROCM102-LINUX.sh [OPTIONS]

Options:
  --mode build|tune|all    Stage to run (default: all)
  --llama-dir PATH         Path to llama.cpp checkout (default: ../llama.cpp)
  --build-dir PATH         CMake build directory (default: build-rocm102-gemma4)
  --out-file PATH          hipBLASLt tuning output file (default: gemma4_gfx1101_rocm102.txt)
  --jobs N                 Parallel build jobs (default: 8 for Ryzen 7 9700X)
  --stream-k               Enable Origami + Stream-K (TENSILE_SOLUTION_SELECTION_METHOD=2)
  --dry-run                Print exact CMake / hipblaslt-bench commands without executing
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)       MODE="$2"; shift 2 ;;
    --llama-dir)  LLAMA_DIR="$2"; shift 2 ;;
    --build-dir)  BUILD_DIR="$2"; shift 2 ;;
    --out-file)   OUT_FILE="$2"; shift 2 ;;
    --jobs)       JOBS="$2"; shift 2 ;;
    --stream-k)   USE_STREAM_K=1; shift ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${MODE}" in
  build|tune|all) ;;
  *) echo "Error: invalid --mode '${MODE}'" >&2; exit 2 ;;
esac

run_cmd() {
  if [[ ${DRY_RUN} -eq 1 ]]; then
    printf '  [DRY-RUN] %s\n' "$*"
  else
    eval "$@"
  fi
}

if [[ "${MODE}" == "build" || "${MODE}" == "all" ]]; then
  echo "=== Stage 1: ROCm 10.2.0 (gfx1101) Release Build (GGML_HIP_ROCWMMA_FATTN=OFF, GGML_VULKAN=OFF) ==="
  HIP_CXX_CMD='HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -p)"'
  CMAKE_CMD="${HIP_CXX_CMD} cmake -S \"${LLAMA_DIR}\" -B \"${BUILD_DIR}\" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGGML_VULKAN=OFF \
    -DAMDGPU_TARGETS=gfx1101 \
    -DGPU_TARGETS=gfx1101 \
    -DGGML_HIP_NO_VMM=ON \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_HIP_ROCWMMA_FATTN=OFF \
    -DGGML_HIP_MMQ_MFMA=OFF \
    -DGGML_CUDA_FA=ON \
    -DGGML_CUDA_FA_QUANTS=\"f16-f16;q8_0-q8_0;q4_0-q4_0\""
  run_cmd "${CMAKE_CMD}"
  run_cmd "cmake --build \"${BUILD_DIR}\" --target llama-server llama-bench llama-perplexity test-backend-ops -j \"${JOBS}\""
fi

if [[ "${MODE}" == "tune" || "${MODE}" == "all" ]]; then
  echo "=== Stage 2: hipBLASLt 1.5.0 Offline GEMM Tuning for Gemma 4 (26B-A4B, 12B, E4B, E2B) ==="
  SEL_METHOD=0
  [[ ${USE_STREAM_K} -eq 1 ]] && SEL_METHOD=2

  if command -v amd-smi >/dev/null 2>&1; then
    run_cmd "sudo amd-smi set --perf-level STABLE_STD || true"
  else
    echo "  [INFO] amd-smi not in PATH; on bare-metal ROCm 10.2.0 lock clocks with 'sudo amd-smi set --perf-level STABLE_STD'"
  fi

  # Exact Gemma 4 (M, K) shapes across all 4 models:
  #   26B-A4B: 2816x2112, 2112x2816, 4096x2816, 2048x2816, 8192x2816, 1024x2816, 128x2816
  #   12B    : 15360x3840, 3840x15360, 4096x3840, 2048x3840
  #   E4B    : 10240x2560, 2560x10240, 256x2560, 2560x256
  #   E2B    : 6144x1536, 1536x6144, 2048x1536, 4096x1536, 256x1536
  SHAPES=(
    "2112 2816" "2816 2112" "4096 2816" "2048 2816" "8192 2816" "1024 2816" "128 2816"
    "15360 3840" "3840 15360" "4096 3840" "2048 3840"
    "10240 2560" "2560 10240" "256 2560" "2560 256"
    "6144 1536" "1536 6144" "2048 1536" "4096 1536" "256 1536"
  )
  N_BUCKETS=(1 2 4 64 128 256 512 1024)

  echo "  Shapes: ${#SHAPES[@]} (M,K) pairs x ${#N_BUCKETS[@]} N-buckets -> ${OUT_FILE} (SEL_METHOD=${SEL_METHOD})"
  for pair in "${SHAPES[@]}"; do
    read -r M K <<< "${pair}"
    for N in "${N_BUCKETS[@]}"; do
      run_cmd "HIPBLASLT_TUNING_FILE=\"${OUT_FILE}\" HIPBLASLT_TUNING_USER_MAX_WORKSPACE=134217728 TENSILE_SOLUTION_SELECTION_METHOD=${SEL_METHOD} hipblaslt-bench --api_method c -m ${M} -n ${N} -k ${K} --a_type f16_r --b_type f16_r --c_type f32_r --d_type f32_r --compute_type f32_r --transA T --transB N --requested_solution -1 --cold_iters 5 --iters 20"
    done
  done
  echo "=== Done! Export at runtime: export ROCBLAS_USE_HIPBLASLT=1 HIPBLASLT_TUNING_OVERRIDE_FILE=$(pwd)/${OUT_FILE} ==="
fi
