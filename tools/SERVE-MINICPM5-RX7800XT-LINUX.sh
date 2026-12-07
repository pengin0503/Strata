#!/usr/bin/env bash
# ==============================================================================
# SERVE-MINICPM5-RX7800XT-LINUX.sh
# Turnkey Ubuntu 24.04.5 LTS + ROCm 10.2.0 Launcher for MiniCPM5-15B-A2.5B + DSpark
# on RX 7800 XT 16 GB (gfx1101, 15.50 GiB cap) + Ryzen 7 9700X + 32 GB DDR5 (0-SSD).
# ==============================================================================
set -euo pipefail

PRESET="coding-agent"
MODEL_PATH=""
DRAFT_MODEL=""
CTX_LEN=""
KV_TYPE=""
DSPARK_BLOCK="7"
NO_DSPARK=0
PIN_ZEN5_CORES=0
HOST="127.0.0.1"
PORT="8080"
SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)         PRESET="$2"; shift 2 ;;
    --model)          MODEL_PATH="$2"; shift 2 ;;
    --draft-model)    DRAFT_MODEL="$2"; shift 2 ;;
    --ctx)            CTX_LEN="$2"; shift 2 ;;
    --kv)             KV_TYPE="$2"; shift 2 ;;
    --dspark-block)   DSPARK_BLOCK="$2"; shift 2 ;;
    --no-dspark)      NO_DSPARK=1; shift ;;
    --pin-zen5-cores) PIN_ZEN5_CORES=1; shift ;;
    --host)           HOST="$2"; shift 2 ;;
    --port)           PORT="$2"; shift 2 ;;
    --server-bin)     SERVER_BIN="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--preset coding-agent|ja-chat|256k-vram|512k-zero-ssd|baseline] --model PATH [--draft-model PATH] [--ctx N] [--kv f16|q8_0|k8v4|q4_0] [--dry-run]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${PRESET}" in
  coding-agent|ja-chat|256k-vram|512k-zero-ssd|baseline) ;;
  *) echo "Error: invalid --preset '${PRESET}'" >&2; exit 2 ;;
esac

if [[ -z "${MODEL_PATH}" ]]; then
  if [[ ${DRY_RUN} -eq 1 ]]; then MODEL_PATH="MiniCPM5-15B-A2.5B-Q5_K_M.gguf"; else echo "Error: --model PATH is required" >&2; exit 2; fi
fi

if [[ -z "${CTX_LEN}" ]]; then
  case "${PRESET}" in
    coding-agent|ja-chat|baseline) CTX_LEN="131072" ;;
    256k-vram)                     CTX_LEN="262144" ;;
    512k-zero-ssd)                 CTX_LEN="524288" ;;
  esac
fi

if [[ -z "${KV_TYPE}" ]]; then
  case "${PRESET}" in
    coding-agent|ja-chat) KV_TYPE="q8_0" ;;
    256k-vram|512k-zero-ssd) KV_TYPE="q4_0" ;;
    baseline)             KV_TYPE="f16" ;;
  esac
fi

CTK="q8_0"; CTV="q8_0"
case "${KV_TYPE}" in
  f16)  CTK="f16";  CTV="f16" ;;
  q8_0) CTK="q8_0"; CTV="q8_0" ;;
  k8v4) CTK="q8_0"; CTV="q4_0" ;;
  q4_0) CTK="q4_0"; CTV="q4_0" ;;
  *) echo "Error: invalid --kv '${KV_TYPE}'" >&2; exit 2 ;;
esac

ENV_ARGS=(-u HSA_OVERRIDE_GFX_VERSION -u GPU_MAX_HW_QUEUES)
if [[ "${PRESET}" == "baseline" ]]; then
  ENV_ARGS+=(
    "ROCBLAS_USE_HIPBLASLT=0"
    "STRATA_MINICPM5_RDNA3_FA=0"
    "STRATA_MINICPM5_MOE_RDNA3=0"
    "STRATA_MINICPM5_DUAL_STREAM=0"
    "STRATA_MINICPM5_NT_MALL=0"
    "STRATA_MINICPM5_PREFETCH_ROUTE=0"
    "STRATA_MINICPM5_DSPARK=0"
  )
else
  ENV_ARGS+=("ROCBLAS_USE_HIPBLASLT=1")
fi

TEMP="0.7"
[[ "${PRESET}" == "coding-agent" ]] && TEMP="0.6"
[[ "${PRESET}" == "baseline" ]] && TEMP="0.0"

ARGV=(
  "${SERVER_BIN}"
  -m "${MODEL_PATH}"
  --host "${HOST}" --port "${PORT}"
  -c "${CTX_LEN}" -np 1 -b 2048 -ub 512 -ngl 99 -fa on --jinja --no-mmap
  -ctk "${CTK}" -ctv "${CTV}"
  --temp "${TEMP}" --top-p 0.95 --min-p 0
)

if [[ ${NO_DSPARK} -eq 0 && -n "${DRAFT_MODEL}" && "${PRESET}" != "baseline" ]]; then
  ARGV+=(
    -md "${DRAFT_MODEL}"
    --spec-type draft-dspark
    --spec-draft-n-max "${DSPARK_BLOCK}"
    --n-gpu-layers-draft 99
    --spec-draft-type-k "${CTK}"
    --spec-draft-type-v "${CTV}"
  )
fi

echo "=== MiniCPM5-15B-A2.5B RX 7800 XT Linux ROCm 10.2.0 Server ==="
echo "  Preset  : ${PRESET} | Context: ${CTX_LEN} | KV: ${CTK}/${CTV} | DSpark block: ${DSPARK_BLOCK}"
if [[ ${DRY_RUN} -eq 1 ]]; then
  printf '  env'
  printf ' %q' "${ENV_ARGS[@]}" "${ARGV[@]}"
  printf '\n'
  exit 0
fi

if [[ ${PIN_ZEN5_CORES} -eq 1 ]] && command -v taskset >/dev/null 2>&1; then
  exec taskset -c 0-6 env "${ENV_ARGS[@]}" "${ARGV[@]}"
fi
exec env "${ENV_ARGS[@]}" "${ARGV[@]}"
