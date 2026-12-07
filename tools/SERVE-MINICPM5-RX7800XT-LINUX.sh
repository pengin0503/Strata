#!/usr/bin/env bash
# ==============================================================================
# SERVE-MINICPM5-RX7800XT-LINUX.sh
# Turnkey Ubuntu 24.04.5 LTS + ROCm 10.2.0 Launcher for MiniCPM5-15B-A2.5B + DSpark
# on RX 7800 XT 16 GB (gfx1101, 15.50 GiB cap) + Ryzen 7 9700X + 32 GB DDR5 (0-SSD).
# Primary targets: 256K-512K (Q5_K_M / Q4_K_M / IQ4_NL + OctaveKV 3-bit / Q4_0).
# ==============================================================================
set -euo pipefail

PRESET="256k-q5-vram"
MODEL_PATH=""
DRAFT_MODEL=""
CTX_LEN=""
KV_TYPE=""
DSPARK_BLOCK=""
NO_DSPARK=0
ENABLE_OPT=0
ENABLE_QWEN4_PORTS=0
PIN_ZEN5_CORES=0
HOST="127.0.0.1"
PORT="8080"
SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: SERVE-MINICPM5-RX7800XT-LINUX.sh [OPTIONS]

Presets (default: 256k-q5-vram):
  256k-q5-vram         256K ctx, Q5_K_M, q4_0 KV, 100% VRAM + DSpark block-7
  512k-q5-octave-vram  512K ctx, Q5_K_M, octave3 KV, 100% VRAM + DSpark block-7
  512k-q5-ram-hybrid   512K ctx, Q5_K_M, q4_0 KV, 0-SSD RAM-hybrid + DSpark block-5
  512k-q4-vram         512K ctx, Q4_K_M, octave3 KV, 100% VRAM + DSpark block-7
  512k-iq4nl-vram      512K ctx, IQ4_NL, octave3 KV, 100% VRAM + DSpark block-7
  coding-agent         256K ctx, Q5_K_M, q4_0 KV, temp=0.6, 100% VRAM + DSpark block-7
  ja-chat              256K ctx, Q5_K_M, q4_0 KV, temp=0.7, 100% VRAM + DSpark block-7
  baseline             128K ctx, f16 KV, temp=0.0, all 12 STRATA_MINICPM5_* flags=0

Options:
  --preset NAME         Preset name (default: 256k-q5-vram)
  --model PATH          Path to MiniCPM5 GGUF model (required unless --dry-run)
  --draft-model PATH    Optional DSpark draft GGUF (alias: --draft)
  --ctx N               Context length override
  --kv FMT              KV format: octave3 | q4_0 | k8v4 | q8_0 | f16
  --dspark-block N      DSpark speculative block size override (default: 7 VRAM, 5 hybrid)
  --no-dspark           Disable DSpark speculative decoding
  --enable-opt          Enable core 6 STRATA_MINICPM5_* RDNA3/DSpark flags
  --enable-qwen4-ports  Opt-in enable 6 Qwen4-ported STRATA_MINICPM5_* flags
  --pin-zen5-cores      Pin to Ryzen 7 9700X physical cores 0-6 (taskset -c 0-6)
  --host ADDR           Bind host (default: 127.0.0.1)
  --port N              Bind port (default: 8080)
  --server-bin PATH     llama-server binary path (default: llama-server)
  --dry-run             Print resolved env and command without launching
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)             PRESET="$2"; shift 2 ;;
    --model)              MODEL_PATH="$2"; shift 2 ;;
    --draft-model|--draft) DRAFT_MODEL="$2"; shift 2 ;;
    --ctx)                CTX_LEN="$2"; shift 2 ;;
    --kv)                 KV_TYPE="$2"; shift 2 ;;
    --dspark-block)       DSPARK_BLOCK="$2"; shift 2 ;;
    --no-dspark)          NO_DSPARK=1; shift ;;
    --enable-opt)         ENABLE_OPT=1; shift ;;
    --enable-qwen4-ports) ENABLE_QWEN4_PORTS=1; shift ;;
    --pin-zen5-cores)     PIN_ZEN5_CORES=1; shift ;;
    --host)               HOST="$2"; shift 2 ;;
    --port)               PORT="$2"; shift 2 ;;
    --server-bin)         SERVER_BIN="$2"; shift 2 ;;
    --dry-run)            DRY_RUN=1; shift ;;
    -h|--help)            usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${PRESET}" in
  256k-q5-vram|512k-q5-octave-vram|512k-q5-ram-hybrid|512k-q4-vram|512k-iq4nl-vram|coding-agent|ja-chat|baseline) ;;
  *) echo "Error: invalid --preset '${PRESET}'" >&2; exit 2 ;;
esac

if [[ -z "${MODEL_PATH}" ]]; then
  if [[ ${DRY_RUN} -eq 1 ]]; then
    case "${PRESET}" in
      512k-q4-vram)    MODEL_PATH="MiniCPM5-15B-A2.5B-Q4_K_M.gguf" ;;
      512k-iq4nl-vram) MODEL_PATH="MiniCPM5-15B-A2.5B-IQ4_NL.gguf" ;;
      *)               MODEL_PATH="MiniCPM5-15B-A2.5B-Q5_K_M.gguf" ;;
    esac
  else
    echo "Error: --model PATH is required" >&2
    exit 2
  fi
fi

if [[ -z "${CTX_LEN}" ]]; then
  case "${PRESET}" in
    256k-q5-vram|coding-agent|ja-chat)                         CTX_LEN="262144" ;;
    512k-q5-octave-vram|512k-q5-ram-hybrid|512k-q4-vram|512k-iq4nl-vram) CTX_LEN="524288" ;;
    baseline)                                                  CTX_LEN="131072" ;;
  esac
fi

if [[ -z "${KV_TYPE}" ]]; then
  case "${PRESET}" in
    256k-q5-vram|512k-q5-ram-hybrid|coding-agent|ja-chat) KV_TYPE="q4_0" ;;
    512k-q5-octave-vram|512k-q4-vram|512k-iq4nl-vram)     KV_TYPE="octave3" ;;
    baseline)                                             KV_TYPE="f16" ;;
  esac
fi

if [[ -z "${DSPARK_BLOCK}" ]]; then
  case "${PRESET}" in
    512k-q5-ram-hybrid) DSPARK_BLOCK="5" ;;
    *)                  DSPARK_BLOCK="7" ;;
  esac
fi

CTK="q4_0"; CTV="q4_0"
case "${KV_TYPE}" in
  f16)     CTK="f16";  CTV="f16" ;;
  q8_0)    CTK="q8_0"; CTV="q8_0" ;;
  k8v4)    CTK="q8_0"; CTV="q4_0" ;;
  q4_0)    CTK="q4_0"; CTV="q4_0" ;;
  octave3) CTK="q4_0"; CTV="q4_0" ;;
  *) echo "Error: invalid --kv '${KV_TYPE}'" >&2; exit 2 ;;
esac

HYBRID_MODE=0
if [[ "${PRESET}" == "512k-q5-ram-hybrid" ]]; then
  HYBRID_MODE=1
fi

ENV_ARGS=(-u HSA_OVERRIDE_GFX_VERSION -u GPU_MAX_HW_QUEUES)
if [[ "${PRESET}" == "baseline" ]]; then
  # Baseline explicitly disables all 12 STRATA_MINICPM5_* flags (strict Delta-KLD = 0.0 reference)
  ENV_ARGS+=(
    "ROCBLAS_USE_HIPBLASLT=0"
    "STRATA_MINICPM5_RDNA3_FA=0"
    "STRATA_MINICPM5_MOE_RDNA3=0"
    "STRATA_MINICPM5_DUAL_STREAM=0"
    "STRATA_MINICPM5_NT_MALL=0"
    "STRATA_MINICPM5_PREFETCH_ROUTE=0"
    "STRATA_MINICPM5_DSPARK=0"
    "STRATA_MINICPM5_OCTAVE_KV=0"
    "STRATA_MINICPM5_HOTSET_REBALANCE=0"
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT=0"
    "STRATA_MINICPM5_TRUSTKL_TOPK=0"
    "STRATA_MINICPM5_MONOMOE=0"
    "STRATA_MINICPM5_OS_TUNE=0"
  )
else
  ENV_ARGS+=("ROCBLAS_USE_HIPBLASLT=1")
  OCTAVE_SET=0
  if [[ "${KV_TYPE}" == "octave3" ]]; then
    ENV_ARGS+=("STRATA_MINICPM5_OCTAVE_KV=1")
    OCTAVE_SET=1
  fi
  if [[ ${HYBRID_MODE} -eq 1 ]]; then
    ENV_ARGS+=("GGML_CUDA_DISABLE_GRAPHS=1")
  fi
  if [[ ${ENABLE_OPT} -eq 1 ]]; then
    ENV_ARGS+=(
      "STRATA_MINICPM5_RDNA3_FA=1"
      "STRATA_MINICPM5_MOE_RDNA3=1"
      "STRATA_MINICPM5_DUAL_STREAM=1"
      "STRATA_MINICPM5_NT_MALL=1"
      "STRATA_MINICPM5_PREFETCH_ROUTE=1"
      "STRATA_MINICPM5_DSPARK=1"
    )
  fi
  if [[ ${ENABLE_QWEN4_PORTS} -eq 1 ]]; then
    if [[ ${OCTAVE_SET} -eq 0 ]]; then
      ENV_ARGS+=("STRATA_MINICPM5_OCTAVE_KV=1")
    fi
    ENV_ARGS+=(
      "STRATA_MINICPM5_HOTSET_REBALANCE=1"
      "STRATA_MINICPM5_ZEN5_COLD_EXPERT=1"
      "STRATA_MINICPM5_TRUSTKL_TOPK=1"
      "STRATA_MINICPM5_MONOMOE=1"
      "STRATA_MINICPM5_OS_TUNE=1"
    )
  fi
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

if [[ ${HYBRID_MODE} -eq 1 ]]; then
  ARGV+=(--fit off)
fi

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
echo "  Preset  : ${PRESET} | Context: ${CTX_LEN} | KV: ${KV_TYPE} (${CTK}/${CTV}) | DSpark block: ${DSPARK_BLOCK}"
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
