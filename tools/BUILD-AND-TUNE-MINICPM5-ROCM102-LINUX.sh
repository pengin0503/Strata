#!/usr/bin/env bash
# ==============================================================================
# BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh
# Builds strata-llama for gfx1101 (ROCm 10.2.0, GGML_VULKAN=OFF) and runs
# hipBLASLt 1.5.0 offline tuning for MiniCPM5-15B-A2.5B + DSpark GEMM shapes.
# ==============================================================================
set -euo pipefail

MODE="all"
LLAMA_DIR="engine/third_party/strata-llama"
BUILD_DIR="build-minicpm5-rocm102"
OUT_FILE="minicpm5_gfx1101_rocm102.txt"
JOBS="$(nproc 2>/dev/null || echo 8)"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)      MODE="$2"; shift 2 ;;
    --llama-dir) LLAMA_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out-file)  OUT_FILE="$2"; shift 2 ;;
    --jobs)      JOBS="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   echo "Usage: $0 [--mode build|tune|all] [--dry-run]"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

if [[ "${MODE}" == "build" || "${MODE}" == "all" ]]; then
  run_cmd bash tools/APPLY-MINICPM5-PATCH.sh
  run_cmd cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGGML_VULKAN=OFF \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_CUDA_FA=ON \
    -DAMDGPU_TARGETS=gfx1101 \
    -DGPU_TARGETS=gfx1101 \
    -DCMAKE_HIP_ARCHITECTURES=gfx1101
  run_cmd cmake --build "${BUILD_DIR}" --target llama-server llama-bench llama-perplexity -j "${JOBS}"
fi

if [[ "${MODE}" == "tune" || "${MODE}" == "all" ]]; then
  # MiniCPM5-15B-A2.5B + DSpark GEMM shapes: M(out) x K(in)
  SHAPES=(
    "4096 2048"    # q_proj (32 x 128)
    "8192 2048"    # gated q_proj / L0 dense gate & up / DSpark MLP
    "256 2048"     # k_proj / v_proj (2 x 128)
    "2048 4096"    # o_proj
    "2048 8192"    # L0 dense down_proj / DSpark MLP down
    "160 2048"     # MoE router (160 experts)
    "512 2048"     # MoE expert gate/up (n_ff_exp=512)
    "1024 2048"    # MoE expert fused gate_up
    "2048 512"     # MoE expert down_proj
    "130560 2048"  # untied lm_head
  )
  for pair in "${SHAPES[@]}"; do
    read -r M K <<< "${pair}"
    for N in 1 8 64 512; do
      run_cmd hipblaslt-bench --api_method c --transA T --transB N \
        -m "${M}" -n "${N}" -k "${K}" \
        --a_type f16_r --b_type f16_r --c_type f32_r --d_type f32_r --compute_type f32_r \
        --rotating 64 --cold_iters 10 --iters 50
    done
  done
  echo "[OK] hipBLASLt tuning sweep complete -> ${OUT_FILE}"
fi
